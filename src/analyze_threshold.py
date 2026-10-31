
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)

import config
from dataset import get_dataloaders
from model import get_model
from utils import get_device

CHECKPOINT = "models/best/oncolens_resnet50_best.pt"
ARCHITECTURE = "resnet50"


def main():
    device = get_device()

    _, val_loader, _, _ = get_dataloaders(
        batch_size=config.BATCH_SIZE
    )

    model = get_model(
        architecture=ARCHITECTURE,
        num_classes=config.NUM_CLASSES,
        freeze_backbone=False,
    )

    model.load_state_dict(
        torch.load(CHECKPOINT, map_location=device)
    )
    model.to(device)
    model.eval()

    y_true = []
    y_prob = []

    with torch.no_grad():
        for images, labels in val_loader:
            outputs = model(images.to(device))
            probabilities = F.softmax(outputs, dim=1)

            y_true.extend(labels.numpy())
            y_prob.extend(probabilities[:, 1].cpu().numpy())

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    print("\nResNet50 — Validation Threshold Analysis")
    print(f"Validation images: {len(y_true)}")
    print(f"ROC-AUC: {roc_auc_score(y_true, y_prob):.4f}\n")

    print(
        f"{'Threshold':>9} {'Accuracy':>9} {'Precision':>10} "
        f"{'Sensitivity':>12} {'Specificity':>12} {'F1':>8}"
    )

    for threshold in np.arange(0.30, 0.701, 0.05):
        y_pred = (y_prob >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).ravel()

        specificity = tn / (tn + fp) if tn + fp else 0.0

        print(
            f"{threshold:9.2f} "
            f"{accuracy_score(y_true, y_pred):9.3f} "
            f"{precision_score(y_true, y_pred, zero_division=0):10.3f} "
            f"{recall_score(y_true, y_pred, zero_division=0):12.3f} "
            f"{specificity:12.3f} "
            f"{f1_score(y_true, y_pred, zero_division=0):8.3f}"
        )


if __name__ == "__main__":
    main()
