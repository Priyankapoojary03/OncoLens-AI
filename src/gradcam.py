"""
gradcam.py

Grad-CAM visualization for OncoLens AI.

Author : Priyanka
Project : OncoLens AI
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

import config

from dataset import get_transforms
from inference import (
    load_model,
    preprocess_for_inference,
)
from utils import get_device, print_separator
from inference import preprocess_for_inference


# ==========================================================
# Target Layer
# ==========================================================

def get_target_layer(model, architecture):

    if architecture == "resnet50":
        return model.layer4[-1]

    elif architecture == "efficientnet_b0":
        return model.features[-1]

    elif architecture == "densenet121":
        return model.features[-1]

    else:
        raise ValueError(f"Unsupported architecture: {architecture}")


# ==========================================================
# GradCAM
# ==========================================================

def run_gradcam(

    image_path,

    checkpoint,

    architecture=config.DEFAULT_MODEL,

    output_path=None

):

    device = get_device()

    image_path = Path(image_path)
    checkpoint = Path(checkpoint)

    if not image_path.exists():

        raise FileNotFoundError(

            f"Image not found:\n{image_path}"

        )

    if not checkpoint.exists():

        raise FileNotFoundError(

            f"Checkpoint not found:\n{checkpoint}"

        )

    print_separator()

    print("OncoLens AI - GradCAM")

    print_separator()

    # =====================================================
    # Load Model
    # =====================================================

    model = load_model(
        checkpoint=checkpoint,
        architecture=architecture,
        device=device,
    )

    # =====================================================
    # Load & Preprocess Image
    # =====================================================

    _, image = preprocess_for_inference(
        str(image_path),
        use_clahe=True,
    )

    transform = get_transforms(train=False)

    input_tensor = transform(image).unsqueeze(0).to(device)
    # =====================================================
    # Prediction
    # =====================================================

    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        prediction = outputs.argmax(dim=1).item()

        confidence = probabilities[0, prediction].item()

    # =====================================================
    # GradCAM
    # =====================================================

    target_layer = get_target_layer(

        model,

        architecture

    )

    cam = GradCAM(

        model=model,

        target_layers=[target_layer]

    )

    grayscale_cam = cam(

        input_tensor=input_tensor

    )[0]

    rgb_image = np.array(

        image.resize(

            (config.IMG_SIZE, config.IMG_SIZE)

        )

    ).astype(np.float32) / 255.0

    visualization = show_cam_on_image(

        rgb_image,

        grayscale_cam,

        use_rgb=True

    )

    # =====================================================
    # Save Image
    # =====================================================

    if output_path is None:

        output_path = (

            Path(config.HEATMAP_DIR)

            / f"{image_path.stem}_gradcam.png"

        )

    else:

        output_path = Path(output_path)

    output_path.parent.mkdir(

        parents=True,

        exist_ok=True

    )

    cv2.imwrite(

        str(output_path),

        cv2.cvtColor(

            visualization,

            cv2.COLOR_RGB2BGR

        )

    )

    # =====================================================
    # Results
    # =====================================================

    print()

    print(f"Prediction : {config.CLASS_NAMES[prediction]}")

    print(f"Confidence : {confidence:.4f}")

    print(f"Saved To   : {output_path}")

    print()

    return prediction, confidence, output_path


# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(

        description="GradCAM for OncoLens AI"

    )

    parser.add_argument(

        "--image",

        required=True,

        help="Input ultrasound image"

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

        "--output",

        default=None,

        help="Optional output image"

    )

    args = parser.parse_args()

    run_gradcam(

        image_path=args.image,

        checkpoint=args.checkpoint,

        architecture=args.arch,

        output_path=args.output

    )