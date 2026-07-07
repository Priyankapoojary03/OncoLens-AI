"""
train.py
Training loop for OncoLens AI.

Usage:
    python src/train.py --data data/processed --arch resnet50 --epochs 30
"""
import argparse
import copy
from csv import writer
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.utils.class_weight import compute_class_weight
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from dataset import get_dataloaders
from model import get_model, unfreeze_last_n_layers
import pandas as pd
#from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

from plots import plot_accuracy, plot_loss

def compute_weighted_loss(labels: np.ndarray, device: torch.device) -> nn.Module:
    classes = np.unique(labels)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)
    return nn.CrossEntropyLoss(weight=weights_tensor)


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, desc="train" if train else "val", leave=False):
            images, labels = images.to(device), labels.to(device)

            if train:
                optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def train_model(data_dir: str, arch: str, epochs: int, batch_size: int, lr: float,
                 unfreeze_epoch: int, output_dir: str, patience: int = 7):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    writer = SummaryWriter("runs/oncolens")

    train_loader, val_loader, labels = get_dataloaders(data_dir, batch_size=batch_size)
    model = get_model(architecture=arch, num_classes=2, freeze_backbone=True).to(device)
    criterion = compute_weighted_loss(labels, device)
    optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(epochs):
        start = time.time()

        if epoch == unfreeze_epoch:
            print(f"Epoch {epoch}: unfreezing last layers for fine-tuning")
            unfreeze_last_n_layers(model, n=20)
            optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr * 0.1)

        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Loss/Validation", val_loss, epoch)

        writer.add_scalar("Accuracy/Train", train_acc, epoch)
        writer.add_scalar("Accuracy/Validation", val_acc, epoch)

        elapsed = time.time() - start
        print(f"Epoch {epoch+1}/{epochs} ({elapsed:.1f}s) | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    model.load_state_dict(best_state)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path / f"oncolens_{arch}_best.pt")
    print(f"Best model saved to {output_path / f'oncolens_{arch}_best.pt'}")

    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train OncoLens AI cyst classifier")
    parser.add_argument("--data", type=str, default="data/processed")
    parser.add_argument("--arch", type=str, default="resnet50", choices=["resnet50", "efficientnet_b0", "densenet121"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--unfreeze-epoch", type=int, default=10, help="Epoch to start fine-tuning backbone")
    parser.add_argument("--output", type=str, default="models")
    args = parser.parse_args()

    train_model(args.data, args.arch, args.epochs, args.batch_size, args.lr,
                args.unfreeze_epoch, args.output)
