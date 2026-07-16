"""
inference.py

Single-image inference pipeline for OncoLens AI.

Author : Priyanka
Project : OncoLens AI
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image

import config

from dataset import get_transforms
from model import get_model
from preprocess import preprocess_image
from utils import get_device


# ==========================================================
# Load Model
# ==========================================================



MODEL_PATHS = {
    "resnet50": "models/best/oncolens_resnet50_best.pt",
    "densenet121": "models/best/oncolens_densenet121_best.pt",
    "efficientnet_b0": "models/best/oncolens_efficientnet_b0_best.pt",
}



DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_model(
    checkpoint: str,
    architecture: str = config.DEFAULT_MODEL,
    device: Optional[torch.device] = None,
):

    if device is None:
        device = get_device()

    checkpoint = Path(checkpoint)

    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{checkpoint}"
        )

    model = get_model(
        architecture=architecture,
        num_classes=config.NUM_CLASSES,
        freeze_backbone=False,
    ).to(device)

    state_dict = torch.load(
        checkpoint,
        map_location=device
    )

    model.load_state_dict(state_dict)

    model.eval()

    return model


# ==========================================================
# Image Preprocessing
# ==========================================================

def preprocess_for_inference(
    image_path: str,
    use_clahe: bool = True,
) -> Tuple[np.ndarray, Image.Image]:

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found:\n{image_path}"
        )

    processed = preprocess_image(
        str(image_path),
        use_clahe=use_clahe
    )

    pil_image = Image.fromarray(processed)

    return processed, pil_image


# ==========================================================
# Predict from PIL Image
# ==========================================================


def load_ensemble_models():
    """Load all three trained ensemble models."""
    return {
        architecture: load_model(
            checkpoint=checkpoint,
            architecture=architecture,
            device=DEVICE,
        )
        for architecture, checkpoint in MODEL_PATHS.items()
    }



def predict_from_pil(
    pil_image: Image.Image,
    model,
    device=None,
):

    if device is None:
        device = next(model.parameters()).device

    transform = get_transforms(train=False)

    input_tensor = transform(
        pil_image
    ).unsqueeze(0).to(device)

    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[0]

        prediction = probabilities.argmax().item()

        confidence = probabilities[
            prediction
        ].item()

    return (
        prediction,
        confidence,
        probabilities.cpu().numpy()
    )


# ==========================================================
# Complete Prediction Pipeline
# ==========================================================


def predict_image(pil_image, models):
    """
    Run weighted ensemble inference on a PIL image.
    """

    probabilities = {}

    for architecture, model in models.items():

        _, _, probs = predict_from_pil(
            pil_image,
            model,
        )

        probabilities[architecture] = float(probs[1])

    malignant_probability = (
        0.60 * probabilities["resnet50"] +
        0.20 * probabilities["densenet121"] +
        0.20 * probabilities["efficientnet_b0"]
    )

    benign_probability = 1.0 - malignant_probability

    prediction = (
        "Malignant"
        if malignant_probability >= 0.52
        else "Benign"
    )

    confidence = (
        malignant_probability
        if prediction == "Malignant"
        else benign_probability
    )

    return {
        "prediction": prediction,
        "confidence": confidence,
        "malignant_probability": malignant_probability,
        "benign_probability": benign_probability,
        "model_probabilities": probabilities,
        "threshold": 0.52,
    }

# ==========================================================
# Find Default Checkpoint
# ==========================================================

def default_checkpoint(
    architecture=config.DEFAULT_MODEL,
):

    checkpoint = (
        Path(config.BEST_MODEL_DIR)
        / f"oncolens_{architecture}_best.pt"
    )

    if checkpoint.exists():
        return checkpoint

    return None