
"""
Evaluate an OncoLens AI model on validation or test data.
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
from utils import get_device, save_text, print_separator


def evaluate(
    checkpoint,
    architecture=config.DEFAULT_MODEL,
    split="test",
    batch_size=config.BATCH_SIZE,
    data_dir=config.PROCESSED_DATA_DIR,
):
    device = get_device()
    checkpoint = Path(checkpoint)

    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    if split not in {"validation", "test"}:
        raise ValueError("Split must be 'validation' or 'test'.")

    # Select the requested fixed dataset split.
    _, val_loader, test_loader, _ = get_dataloaders(
        processed_dir=data_dir,
        batch_size=batch_size,
    )

    loader = val_loader if split == "validation" else test_loader

    # Keep every model/split's reports separate.
    output_dir = (
        Path("results") / "evaluation" / f"{architecture}_{split}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    config.METRIC_DIR = output_dir

    print_separator()
    print(f"OncoLens AI Evaluation — {split.upper()}")
    print(f"Architecture: {architecture}")
    print(f"Checkpoint: {checkpoint}")
    print(f"Images: {len(loader.dataset)}")
    print(f"Output directory: {output_dir}")
    print_separator()

    model = get_model(
        architecture=architecture,
        num_classes=config.NUM_CLASSES,
        freeze_backbone=False,
    )

    state_dict = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    y_true, y_pred, y_prob = [], [], []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            outputs = model(images)
            probabilities = F.softmax(outputs, dim=1)
            predictions = outputs.argmax(dim=1)

            y_true.extend(labels.numpy())
            y_pred.extend(predictions.cpu().numpy())
            y_prob.extend(probabilities[:, 1].cpu().numpy())

    metrics = MetricsCalculator()
    results = metrics.calculate(y_true, y_pred, y_prob)

    metrics.save_classification_report(y_true, y_pred)
    metrics.plot_confusion_matrix(y_true, y_pred)
    metrics.plot_roc_curve(y_true, y_prob)
    metrics.plot_precision_recall_curve(y_true, y_prob)

    summary = [
        "OncoLens AI Evaluation\n",
        f"Split: {split}\n",
        f"Model: {architecture}\n",
        f"Checkpoint: {checkpoint.name}\n\n",
    ]

    for key, value in results.items():
        summary.append(f"{key:<15}: {value:.4f}\n")

    save_text(output_dir / "evaluation_results.txt", "".join(summary))

    print_separator()
    print("Evaluation Results")
    print_separator()

    for key, value in results.items():
        print(f"{key:<15}: {value:.4f}")

    print(f"\nResults saved to: {output_dir.resolve()}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate OncoLens AI on validation or test data"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--arch",
        default=config.DEFAULT_MODEL,
        choices=config.SUPPORTED_MODELS,
    )
    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="test",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.BATCH_SIZE,
    )
    parser.add_argument("--data", default=config.PROCESSED_DATA_DIR)

    args = parser.parse_args()

    evaluate(
        checkpoint=args.checkpoint,
        architecture=args.arch,
        split=args.split,
        batch_size=args.batch_size,
        data_dir=args.data,
    )
