"""Three-model ensemble for OncoLens AI."""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from dataset import get_dataloaders
from model import get_model


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODELS = {
    "resnet50": "models/best/oncolens_resnet50_best.pt",
    "densenet121": "models/best/oncolens_densenet121_best.pt",
    "efficientnet_b0": "models/best/oncolens_efficientnet_b0_best.pt",
}


def load_model(architecture, checkpoint):
    model = get_model(
        architecture=architecture,
        freeze_backbone=False,
    ).to(DEVICE)

    state = torch.load(
        checkpoint,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state)
    model.eval()

    return model


@torch.no_grad()
def predict(model, loader):
    probabilities = []
    labels = []

    for images, targets in loader:
        images = images.to(DEVICE)

        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)[:, 1]

        probabilities.extend(probs.cpu().numpy())
        labels.extend(targets.numpy())

    return np.array(probabilities), np.array(labels)


def calculate_metrics(labels, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn = ((labels == 0) & (predictions == 0)).sum()
    fp = ((labels == 0) & (predictions == 1)).sum()

    specificity = tn / (tn + fp)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(
            labels, predictions, zero_division=0
        ),
        "sensitivity": recall_score(labels, predictions),
        "specificity": specificity,
        "f1": f1_score(labels, predictions),
        "auc": roc_auc_score(labels, probabilities),
    }


def find_best_ensemble(probabilities, labels):
    best = None

    for w1 in np.arange(0, 1.01, 0.1):
        for w2 in np.arange(0, 1.01 - w1, 0.1):
            w3 = 1 - w1 - w2

            ensemble = (
                w1 * probabilities[0]
                + w2 * probabilities[1]
                + w3 * probabilities[2]
            )

            for threshold in np.arange(0.30, 0.71, 0.02):
                result = calculate_metrics(
                    labels,
                    ensemble,
                    threshold,
                )

                if result["specificity"] < 0.75:
                    continue

                score = (
                    0.5 * result["sensitivity"]
                    + 0.3 * result["f1"]
                    + 0.2 * result["specificity"]
                )

                if best is None or score > best["score"]:
                    best = {
                        "weights": (w1, w2, w3),
                        "threshold": threshold,
                        "score": score,
                        "metrics": result,
                    }

    return best


def print_metrics(title, result):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    for name, value in result.items():
        print(f"{name.capitalize():<12}: {value:.4f}")


def main():
    print(f"Using Device : {DEVICE}")

    _, val_loader, test_loader, _ = get_dataloaders()

    val_probs = []
    test_probs = []

    for architecture, checkpoint in MODELS.items():
        print(f"\nLoading {architecture}...")

        model = load_model(architecture, checkpoint)

        val_prob, val_labels = predict(model, val_loader)
        test_prob, test_labels = predict(model, test_loader)

        val_probs.append(val_prob)
        test_probs.append(test_prob)

    print("\nSearching validation set for best ensemble...")

    best = find_best_ensemble(
        np.array(val_probs),
        val_labels,
    )

    weights = best["weights"]
    threshold = best["threshold"]

    print("\nBest Validation Configuration")
    print("=" * 60)
    print(f"ResNet50 Weight       : {weights[0]:.2f}")
    print(f"DenseNet121 Weight    : {weights[1]:.2f}")
    print(f"EfficientNet-B0 Weight: {weights[2]:.2f}")
    print(f"Decision Threshold    : {threshold:.2f}")

    print_metrics(
        "Validation Ensemble Results",
        best["metrics"],
    )

    test_ensemble = (
        weights[0] * test_probs[0]
        + weights[1] * test_probs[1]
        + weights[2] * test_probs[2]
    )

    test_results = calculate_metrics(
        test_labels,
        test_ensemble,
        threshold,
    )

    print_metrics(
        "Final Test Ensemble Results",
        test_results,
    )


if __name__ == "__main__":
    main()
