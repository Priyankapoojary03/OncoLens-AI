"""Evaluate the OncoLens AI weighted ensemble."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    auc,
)

import matplotlib.pyplot as plt

import config
from dataset import get_dataloaders
from model import get_model
from utils import get_device


WEIGHTS = {
    "resnet50": 0.60,
    "densenet121": 0.20,
    "efficientnet_b0": 0.20,
}

CHECKPOINTS = {
    "resnet50": Path("models/best/oncolens_resnet50_best.pt"),
    "densenet121": Path("models/best/oncolens_densenet121_best.pt"),
    "efficientnet_b0": Path("models/best/oncolens_efficientnet_b0_best.pt"),
}


def load_ensemble(device):
    models = {}

    for architecture, checkpoint in CHECKPOINTS.items():
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Missing {architecture} checkpoint: {checkpoint}"
            )

        print(f"Loading {architecture}: {checkpoint}")

        model = get_model(
            architecture=architecture,
            num_classes=config.NUM_CLASSES,
            freeze_backbone=False,
        )

        state = torch.load(checkpoint, map_location=device)
        model.load_state_dict(state)

        model.to(device)
        model.eval()

        models[architecture] = model

    return models


def calculate_metrics(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    roc_auc = (
        roc_auc_score(y_true, y_prob)
        if len(np.unique(y_true)) == 2
        else float("nan")
    )

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1 Score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "ROC AUC": roc_auc,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
    }, (tn, fp, fn, tp)


def save_plots(y_true, y_prob, output_dir):
    if len(np.unique(y_true)) != 2:
        print("Skipping ROC and PR curves: only one class present.")
        return

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7, 5))
    plt.plot(
        fpr,
        tpr,
        label=f"Ensemble ROC (AUC = {roc_auc:.4f})",
    )
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier",
    )
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("OncoLens AI Ensemble ROC Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=300)
    plt.close()

    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(
        y_true,
        y_prob,
    )

    pr_auc = auc(recall, precision)

    plt.figure(figsize=(7, 5))
    plt.plot(
        recall,
        precision,
        label=f"Ensemble PR (AUC = {pr_auc:.4f})",
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("OncoLens AI Ensemble Precision-Recall Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        output_dir / "precision_recall_curve.png",
        dpi=300,
    )
    plt.close()


def evaluate(split):
    device = get_device()

    output_dir = Path(
        f"results/evaluation/ensemble_{split}"
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"\nEvaluating weighted ensemble on {split} split.")
    print(f"Device: {device}")

    _, val_loader, test_loader, _ = get_dataloaders(
        batch_size=config.BATCH_SIZE
    )

    loader = (
        val_loader
        if split == "validation"
        else test_loader
    )

    models = load_ensemble(device)

    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():
        for images, labels in tqdm(
            loader,
            desc=f"Ensemble {split}",
        ):
            images = images.to(device)

            weighted_probs = None

            for architecture, model in models.items():
                probabilities = F.softmax(
                    model(images),
                    dim=1,
                )

                contribution = (
                    WEIGHTS[architecture] * probabilities
                )

                if weighted_probs is None:
                    weighted_probs = contribution
                else:
                    weighted_probs += contribution

            predictions = weighted_probs.argmax(dim=1)

            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(predictions.cpu().numpy().tolist())
            y_prob.extend(
                weighted_probs[:, 1].cpu().numpy().tolist()
            )

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)

    results, confusion = calculate_metrics(
        y_true,
        y_pred,
        y_prob,
    )

    tn, fp, fn, tp = confusion

    report = classification_report(
        y_true,
        y_pred,
        target_names=config.CLASS_NAMES,
        zero_division=0,
    )

    summary = [
        f"OncoLens AI Weighted Ensemble — {split.title()} Results\n",
        "=" * 55 + "\n",
        f"Split: {split}\n",
        f"Images: {len(y_true)}\n",
        "Weights: ResNet50=0.60, DenseNet121=0.20, "
        "EfficientNet-B0=0.20\n\n",
    ]

    for name, value in results.items():
        summary.append(
            f"{name:<15}: {value:.4f}\n"
        )

    summary.extend([
        "\nConfusion Matrix (actual rows, predicted columns)\n",
        f"TN={tn}, FP={fp}, FN={fn}, TP={tp}\n",
        "\nClassification Report\n",
        report,
    ])

    summary_text = "".join(summary)

    results_file = output_dir / "evaluation_results.txt"

    results_file.write_text(
        summary_text,
        encoding="utf-8",
    )

    # Save predictions
    with (
        output_dir / "predictions.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "actual_label",
            "predicted_label",
            "malignant_probability",
        ])

        writer.writerows(
            zip(y_true, y_pred, y_prob)
        )

    save_plots(
        y_true,
        y_prob,
        output_dir,
    )

    print("\n" + summary_text)
    print(f"\nResults saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate OncoLens AI weighted ensemble."
    )

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
        help="Dataset split to evaluate.",
    )

    args = parser.parse_args()

    evaluate(args.split)