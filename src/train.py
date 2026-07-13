"""
train.py

Professional Training Pipeline for OncoLens AI

Author : Priyanka
Project : OncoLens AI
"""

# ==========================================================
# Standard Library Imports
# ==========================================================

import argparse
import copy
import time
from pathlib import Path

# ==========================================================
# Third-Party Imports
# ==========================================================

import numpy as np
import torch
import torch.nn as nn

from sklearn.utils.class_weight import compute_class_weight

from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from tqdm import tqdm

# ==========================================================
# Project Imports
# ==========================================================

import config

from dataset import get_dataloaders
from logger import TrainingLogger
from model import (
    get_model,
    unfreeze_last_n_layers,
)
from plots import (
    plot_accuracy,
    plot_loss,
)
from utils import (
    count_parameters,
    create_directories,
    format_time,
    get_device,
    print_separator,
    set_seed,
)

# ==========================================================
# Project Initialization
# ==========================================================



# ==========================================================
# Weighted Loss Function
# ==========================================================

def compute_weighted_loss(
    labels: np.ndarray,
    device: torch.device,
) -> nn.CrossEntropyLoss:
    """
    Compute class-balanced CrossEntropyLoss.

    Parameters
    ----------
    labels : np.ndarray
        Array containing training labels.

    device : torch.device
        CPU or CUDA device.

    Returns
    -------
    nn.CrossEntropyLoss
        Weighted CrossEntropyLoss.
    """

    classes = np.unique(labels)

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=labels,
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device,
    )

    print("\nClass Weights")
    print("----------------------------")

    for class_name, weight in zip(config.CLASS_NAMES, class_weights):
        print(f"{class_name:<12}: {weight.item():.4f}")

    print("----------------------------\n")

    return nn.CrossEntropyLoss(
        weight=class_weights
    )

# ==========================================================
# Train One Epoch
# ==========================================================

def train_one_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
):
    """
    Train the model for one epoch.

    Parameters
    ----------
    model : nn.Module
        Neural network model.

    dataloader : DataLoader
        Training DataLoader.

    criterion : nn.Module
        Loss function.

    optimizer : Optimizer
        Optimizer.

    device : torch.device
        CPU or CUDA.

    Returns
    -------
    tuple
        (train_loss, train_accuracy)
    """

    model.train()

    running_loss = 0.0

    running_correct = 0

    total_samples = 0

    progress_bar = tqdm(

        dataloader,

        desc="Training",

        leave=False,

        ncols=100,

    )

    for images, labels in progress_bar:

        images = images.to(device)

        labels = labels.to(device)

        # -----------------------------
        # Reset gradients
        # -----------------------------

        optimizer.zero_grad()

        # -----------------------------
        # Forward Pass
        # -----------------------------

        outputs = model(images)

        loss = criterion(outputs, labels)

        # -----------------------------
        # Backpropagation
        # -----------------------------

        loss.backward()

        optimizer.step()

        # -----------------------------
        # Statistics
        # -----------------------------

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        running_correct += (predictions == labels).sum().item()

        total_samples += labels.size(0)

        progress_bar.set_postfix({

            "Loss": f"{loss.item():.4f}"

        })

    epoch_loss = running_loss / total_samples

    epoch_accuracy = running_correct / total_samples

    return epoch_loss, epoch_accuracy

# ==========================================================
# Validate One Epoch
# ==========================================================

def validate_one_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
):
    """
    Validate the model for one epoch.

    Parameters
    ----------
    model : nn.Module
        Neural network model.

    dataloader : DataLoader
        Validation DataLoader.

    criterion : nn.Module
        Loss function.

    device : torch.device
        CPU or CUDA.

    Returns
    -------
    tuple
        (validation_loss, validation_accuracy)
    """

    model.eval()

    running_loss = 0.0

    running_correct = 0

    total_samples = 0

    progress_bar = tqdm(

        dataloader,

        desc="Validation",

        leave=False,

        ncols=100,

    )

    with torch.no_grad():

        for images, labels in progress_bar:

            images = images.to(device)

            labels = labels.to(device)

            # -----------------------------
            # Forward Pass
            # -----------------------------

            outputs = model(images)

            loss = criterion(outputs, labels)

            # -----------------------------
            # Statistics
            # -----------------------------

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            running_correct += (predictions == labels).sum().item()

            total_samples += labels.size(0)

            progress_bar.set_postfix({

                "Loss": f"{loss.item():.4f}"

            })

    epoch_loss = running_loss / total_samples

    epoch_accuracy = running_correct / total_samples

    return epoch_loss, epoch_accuracy

# ==========================================================
# Train Model
# ==========================================================

def train_model(
    data_dir: str,
    architecture: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    unfreeze_epoch: int,
    output_dir: str,
    patience: int,
):
    """
    Complete training pipeline.

    Returns
    -------
    tuple
        (trained_model, history)
    """
    best_epoch = 0

    current_lr = learning_rate

    print_separator()

    print("Loading Dataset...")

    train_loader, val_loader,test_loader, labels = get_dataloaders(

        processed_dir=data_dir,

        batch_size=batch_size,

        val_split=config.VALIDATION_SPLIT,

        seed=config.SEED,

        )

    print("Dataset Loaded Successfully")

    print_separator()

    print(f"Training Images   : {len(train_loader.dataset)}")
    print(f"Validation Images : {len(val_loader.dataset)}")
    print(f"Testing Images    : {len(test_loader.dataset)}")

    total_images = (
        len(train_loader.dataset)
        + len(val_loader.dataset)
        + len(test_loader.dataset)
    )

    print(f"Total Images      : {total_images}")
    print_separator()

    print("Loading Model...")

    model = get_model(

        architecture=architecture,

        num_classes=config.NUM_CLASSES,

        freeze_backbone=config.FREEZE_BACKBONE,

    ).to(DEVICE)

    print(model)
    print_separator()

    print(

       f"Using Architecture : "

       f"{architecture.upper()}"

    )

    print_separator()

    print(

        f"Trainable Parameters : {count_parameters(model):,}"

    )

    print_separator()
        # ======================================================
    # Loss Function
    # ======================================================
    train_indices = np.asarray(train_loader.dataset.indices)

    train_labels = labels[train_indices]

    criterion = compute_weighted_loss(

        train_labels,

        DEVICE,

    )

    # ======================================================
    # Optimizer
    # ======================================================

    optimizer = Adam(

        filter(

            lambda parameter: parameter.requires_grad,

            model.parameters(),

        ),

        lr=learning_rate,

    )

    # ======================================================
    # Learning Rate Scheduler
    # ======================================================

    scheduler = ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=3,
)

    # ======================================================
    # Logger
    # ======================================================

    logger = TrainingLogger(

        log_dir=config.TENSORBOARD_DIR,

        results_dir=config.RESULTS_DIR,

        model_dir=config.MODEL_DIR,

    )

    print("Training Logger Initialized")

    print_separator()
        # ======================================================
    # Training State Initialization
    # ======================================================

    best_val_loss = float("inf")

    best_val_accuracy = 0.0

    best_model_state = copy.deepcopy(model.state_dict())

    epochs_without_improvement = 0

    training_start_time = time.time()

    # ======================================================
    # Training History
    # ======================================================

    history = {

    "epoch": [],

    "train_loss": [],

    "val_loss": [],

    "train_acc": [],

    "val_acc": [],

    "learning_rate": [],

}

    print("Training Initialization Complete")

    print_separator()

    print(f"Training {architecture.upper()} for {epochs} epochs...\n")
        # ======================================================
    # Training Loop
    # ======================================================

    for epoch in range(epochs):

        epoch_start_time = time.time()

        print_separator()

        print(f"Epoch [{epoch + 1}/{epochs}]")

        print_separator()

        # --------------------------------------------------
        # Fine-Tuning
        # --------------------------------------------------

        if epoch == unfreeze_epoch:

            print("Starting Fine-Tuning...")

            unfreeze_last_n_layers(model, n=20)

            optimizer = Adam(

                filter(

                    lambda parameter: parameter.requires_grad,

                    model.parameters(),

                ),

                lr=learning_rate * 0.1,

            )
            
            print(f"Fine-Tuning Learning Rate : {learning_rate * 0.1:.8f}")
            
            scheduler = ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=3,
            )

            print("Backbone Unfrozen")

            print_separator()

        # --------------------------------------------------
        # Train
        # --------------------------------------------------

        train_loss, train_accuracy = train_one_epoch(

            model,

            train_loader,

            criterion,

            optimizer,

            DEVICE,

        )

        # --------------------------------------------------
        # Validation
        # --------------------------------------------------

        val_loss, val_accuracy = validate_one_epoch(

            model,

            val_loader,

            criterion,

            DEVICE,

        )

        # --------------------------------------------------
        # Scheduler
        # --------------------------------------------------

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        # --------------------------------------------------
        # Save History
        # --------------------------------------------------

        history["epoch"].append(epoch + 1)

        history["train_loss"].append(train_loss)

        history["val_loss"].append(val_loss)

        history["train_acc"].append(train_accuracy)

        history["val_acc"].append(val_accuracy)

        history["learning_rate"].append(current_lr)

        # --------------------------------------------------
        # TensorBoard Logging
        # --------------------------------------------------

        logger.log_epoch(

            epoch + 1,

            train_loss,

            val_loss,

            train_accuracy,

            val_accuracy,

        )

        epoch_time = time.time() - epoch_start_time

        # --------------------------------------------------
        # Console Output
        # --------------------------------------------------

        print(f"Train Loss      : {train_loss:.4f}")

        print(f"Train Accuracy  : {train_accuracy:.4f}")

        print(f"Validation Loss : {val_loss:.4f}")

        print(f"Validation Acc  : {val_accuracy:.4f}")

        print(f"Learning Rate   : {current_lr:.8f}")

        print(f"Epoch Time      : {format_time(epoch_time)}")
                # --------------------------------------------------
        # Best Model
        # --------------------------------------------------
        
        if val_loss < best_val_loss:

            best_epoch = epoch + 1
            

            best_val_loss = val_loss

            best_val_accuracy = val_accuracy

            best_model_state = copy.deepcopy(
                model.state_dict()
            )

            logger.save_best_model(
                model,
                architecture,
            )
            print(
                f"Validation Loss Improved ({best_val_loss:.4f})\n"
                f"Best Epoch : {best_epoch}"
            )

            epochs_without_improvement = 0

            print("🏆 New Best Model Saved")

        else:

            epochs_without_improvement += 1

        # --------------------------------------------------
        # Save Checkpoint
        # --------------------------------------------------

        if (

            (epoch + 1) % config.CHECKPOINT_INTERVAL == 0

            or

            (epoch + 1) == epochs

        ):

            logger.save_checkpoint(

                model,

                optimizer,

                epoch + 1,

                best_val_loss,

                architecture,

            )

        # --------------------------------------------------
        # Early Stopping
        # --------------------------------------------------

        if epochs_without_improvement >= patience:

            print_separator()

            print("Early Stopping Triggered")

            print(

                f"No improvement for "

                f"{patience} consecutive epochs."

            )

            print_separator()

            break

    # ======================================================
    # Restore Best Model
    # ======================================================

    model.load_state_dict(best_model_state)
    print("Best model weights restored.")
    # ======================================================
    # Save Final Trained Model
    # ======================================================

    output_path = Path(output_dir)

    output_path.mkdir(
       parents=True,
      exist_ok=True
    )

    final_model_path = output_path / f"oncolens_{architecture}_final.pt"

    torch.save(
    model.state_dict(),
    final_model_path
  )

    print(f"💾 Final model saved : {final_model_path}")

    total_training_time = time.time() - training_start_time

    print_separator()

    print("Training Completed Successfully")

    print_separator()

    print(f"Best Validation Accuracy : {best_val_accuracy:.4f}")

    print(f"Best Validation Loss     : {best_val_loss:.4f}")

    print(f"Total Training Time      : {format_time(total_training_time)}")

    print_separator()

    # ======================================================
    # Save Training History
    # ======================================================

    logger.save_history(history)

    # ======================================================
    # Generate Training Graphs
    # ======================================================

    plot_accuracy(

        history,

        save_dir=config.GRAPH_DIR,

    )

    plot_loss(

        history,

        save_dir=config.GRAPH_DIR,

    )

    print("Training Graphs Saved")

    # ======================================================
    # Training Summary
    # ======================================================

    summary = (
    f"====================================================\n"
    f"ONCOLENS AI TRAINING SUMMARY\n"
    f"====================================================\n"

    f"Project              : {config.PROJECT_NAME}\n"
    f"Version              : {config.VERSION}\n"

    f"Architecture         : {architecture}\n"

    f"Training Epochs      : {len(history['epoch'])}\n"

    f"Requested Epochs     : {epochs}\n"

    f"Batch Size           : {batch_size}\n"

    f"Learning Rate        : {learning_rate}\n"

    f"Best Validation Acc  : {best_val_accuracy:.4f}\n"

    f"Best Validation Loss : {best_val_loss:.4f}\n"

    f"Final Learning Rate : {current_lr:.8f}\n"

    f"Trainable Parameters : {count_parameters(model):,}\n"

    f"Device               : {DEVICE}\n"

    f"Training Time        : {format_time(total_training_time)}\n"

    f"Best Epoch          : {best_epoch}\n"

    f"====================================================\n"
    )

    logger.save_training_summary(summary)

    print("Training Summary Saved")

    print_separator()
    print("Closing TensorBoard Logger...")

    logger.close()
    print("Training Finished Successfully.")
    print(f"Best Model : models/best/oncolens_{architecture}_best.pt")
    print(f"Final Model: {final_model_path}")
    return model, history

# ==========================================================
# Main Function
# ==========================================================

def main():
    """
    Entry point for model training.
    """
    global DEVICE
    set_seed(config.SEED)

    create_directories()

    DEVICE = get_device()

    print_separator()

    print(f"{config.PROJECT_NAME} Training Pipeline")

    print(f"Version : {config.VERSION}")

    print(f"Device  : {DEVICE}")

    print_separator()

    parser = argparse.ArgumentParser(

        description="Train OncoLens AI Cyst Classification Model"

    )

    parser.add_argument(

        "--data",

        type=str,

        default=config.PROCESSED_DATA_DIR,

        help="Path to processed dataset"

    )

    parser.add_argument(

        "--arch",

        type=str,

        default=config.DEFAULT_MODEL,

        choices=config.SUPPORTED_MODELS,

        help="Model architecture"

    )

    parser.add_argument(

        "--epochs",

        type=int,

        default=config.EPOCHS,

        help="Number of training epochs"

    )

    parser.add_argument(

        "--batch-size",

        type=int,

        default=config.BATCH_SIZE,

        help="Training batch size"

    )

    parser.add_argument(

        "--lr",

        type=float,

        default=config.LEARNING_RATE,

        help="Learning rate"

    )

    parser.add_argument(

        "--output",

        type=str,

        default=config.MODEL_DIR,

        help="Directory for saving trained models"

    )

    parser.add_argument(

        "--patience",

        type=int,

        default=config.PATIENCE,

        help="Early stopping patience"

    )

    args = parser.parse_args()

    train_model(

        data_dir=args.data,

        architecture=args.arch,

        epochs=args.epochs,

        batch_size=args.batch_size,

        learning_rate=args.lr,

        unfreeze_epoch=config.UNFREEZE_EPOCH,

        output_dir=args.output,

        patience=args.patience,

    )


# ==========================================================
# Run Training
# ==========================================================

if __name__ == "__main__":

    main()

