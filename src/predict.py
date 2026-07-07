"""
predict.py

Predict a single ultrasound cyst image using OncoLens AI.

Author : Priyanka
Project : OncoLens AI
"""

import argparse
import sys
from pathlib import Path

import config

from inference import predict_image
from gradcam import run_gradcam
from utils import print_separator


# ==========================================================
# Main
# ==========================================================

def main():

    parser = argparse.ArgumentParser(

        description="OncoLens AI - Single Image Prediction"

    )

    parser.add_argument(

        "--image",

        required=True,

        help="Path to ultrasound image"

    )

    parser.add_argument(

        "--checkpoint",

        required=True,

        help="Path to trained model"

    )

    parser.add_argument(

        "--arch",

        default=config.DEFAULT_MODEL,

        choices=config.SUPPORTED_MODELS,

        help="Model architecture"

    )

    parser.add_argument(

        "--no-clahe",

        action="store_true",

        help="Disable CLAHE preprocessing"

    )

    parser.add_argument(

        "--gradcam",

        action="store_true",

        help="Generate Grad-CAM visualization"

    )

    parser.add_argument(

        "--output",

        default=None,

        help="Optional Grad-CAM output path"

    )

    args = parser.parse_args()

    # ======================================================
    # Validate Input Files
    # ======================================================

    image_path = Path(args.image)

    checkpoint_path = Path(args.checkpoint)

    if not image_path.exists():

        print(

            f"\nImage not found:\n{image_path}",

            file=sys.stderr

        )

        sys.exit(1)

    if not checkpoint_path.exists():

        print(

            f"\nCheckpoint not found:\n{checkpoint_path}",

            file=sys.stderr

        )

        sys.exit(1)

    # ======================================================
    # Prediction
    # ======================================================

    result = predict_image(

        image_path=image_path,

        checkpoint=checkpoint_path,

        architecture=args.arch,

        use_clahe=not args.no_clahe

    )

    # ======================================================
    # Display Results
    # ======================================================

    print_separator()

    print("OncoLens AI Prediction")

    print_separator()

    print(f"Image              : {result['image_path']}")

    print(f"Prediction         : {result['prediction']}")

    print(f"Confidence         : {result['confidence']:.2%}")

    print()

    print("Class Probabilities")

    print("------------------------------")

    for class_name, probability in result["probabilities"].items():

        print(

            f"{class_name:<15}: {probability:.2%}"

        )

    print()

    print(f"Malignant          : {result['is_malignant']}")

    print(f"Device             : {result['device']}")

    print()

    print_separator()

    print(

        "Research Use Only - "

        "Not intended for clinical diagnosis."

    )

    print_separator()

    # ======================================================
    # GradCAM
    # ======================================================

    if args.gradcam:

        print("\nGenerating Grad-CAM...\n")

        _, _, heatmap_path = run_gradcam(

            image_path=image_path,

            checkpoint=checkpoint_path,

            architecture=args.arch,

            output_path=args.output

        )

        print(

            f"\nGrad-CAM saved to:\n{heatmap_path}"

        )


# ==========================================================
# Entry Point
# ==========================================================

if __name__ == "__main__":

    main()