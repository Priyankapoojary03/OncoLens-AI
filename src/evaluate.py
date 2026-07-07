"""
evaluate.py

Evaluate a trained OncoLens AI model.

Author : Priyanka
Project : OncoLens AI
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

import config

from dataset import get_dataloaders
from model import get_model
from metrics import MetricsCalculator
from utils import (
    get_device,
    save_text,
    print_separator
)


def evaluate(
    data_dir=config.PROCESSED_DATA_DIR,
    checkpoint=None,
    architecture=config.DEFAULT_MODEL,
    batch_size=config.BATCH_SIZE,
):

    # =====================================================
    # Device
    # =====================================================

    device = get_device()

    print_separator()

    print("OncoLens AI Evaluation")

    print_separator()

    # =====================================================
    # Check checkpoint
    # =====================================================

    checkpoint = Path(checkpoint)

    if not checkpoint.exists():

        raise FileNotFoundError(

            f"\nCheckpoint not found:\n{checkpoint}"

        )

    # =====================================================
    # Load Dataset
    # =====================================================

    print("\nLoading validation dataset...\n")

    _, val_loader, _ = get_dataloaders(

        processed_dir=data_dir,

        batch_size=batch_size

    )
    print(f"Validation Images : {len(val_loader.dataset)}")
    # =====================================================
    # Load Model
    # =====================================================

    print(f"Loading {architecture} model...\n")

    model = get_model(

        architecture=architecture,

        num_classes=config.NUM_CLASSES,

        freeze_backbone=False

    )

    model.load_state_dict(

        torch.load(

            checkpoint,

            map_location=device

        )

    )

    model.to(device)

    model.eval()
    print("Model loaded successfully.")

    # =====================================================
    # Prediction
    # =====================================================

    y_true = []

    y_pred = []

    y_prob = []

    print("Running inference...\n")

    with torch.no_grad():

        for images, labels in tqdm(

            val_loader,

            desc="Evaluating"

        ):

            images = images.to(device)

            labels = labels.to(device)

            outputs = model(images)

            probabilities = F.softmax(outputs, dim=1)

            predictions = outputs.argmax(dim=1)

            y_true.extend(

                labels.cpu().numpy()

            )

            y_pred.extend(

                predictions.cpu().numpy()

            )

            y_prob.extend(

                probabilities[:, 1].cpu().numpy()

            )

    # =====================================================
    # Metrics
    # =====================================================

    metrics = MetricsCalculator()

    results = metrics.calculate(

        y_true,

        y_pred,

        y_prob

    )

    metrics.save_classification_report(

        y_true,

        y_pred

    )

    metrics.plot_confusion_matrix(

        y_true,

        y_pred

    )

    metrics.plot_roc_curve(

        y_true,

        y_prob

    )

    metrics.plot_precision_recall_curve(

        y_true,

        y_prob

    )

    # =====================================================
    # Save Metrics
    # =====================================================

    summary = []

    summary.append("OncoLens AI Evaluation\n")

    summary.append(f"Model : {architecture}\n")

    summary.append(f"Checkpoint : {checkpoint.name}\n\n")

    for key, value in results.items():

        summary.append(

            f"{key:<15}: {value:.4f}\n"

        )

    summary_text = "".join(summary)

    save_text(

        Path(config.METRIC_DIR) / "evaluation_results.txt",

        summary_text

    )

    # =====================================================
    # Print Results
    # =====================================================

    print_separator()

    print("Evaluation Results")

    print_separator()

    for key, value in results.items():

        print(

            f"{key:<15}: {value:.4f}"

        )

    print("\nResults saved to:")

    print(config.METRIC_DIR)

    return results


# =====================================================
# Main
# =====================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(

        description="Evaluate OncoLens AI model"

    )

    parser.add_argument(

        "--data",

        default=config.PROCESSED_DATA_DIR

    )

    parser.add_argument(

        "--checkpoint",

        required=True,

        help="Path to trained model"

    )

    parser.add_argument(

        "--arch",

        default=config.DEFAULT_MODEL,

        choices=config.SUPPORTED_MODELS

    )

    parser.add_argument(

        "--batch-size",

        default=config.BATCH_SIZE,

        type=int

    )

    args = parser.parse_args()

    evaluate(

        data_dir=args.data,

        checkpoint=args.checkpoint,

        architecture=args.arch,

        batch_size=args.batch_size

    )