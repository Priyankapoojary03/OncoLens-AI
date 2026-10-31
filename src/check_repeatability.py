
"""Check whether repeated predictions are consistent."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import config
from inference import load_model, predict_from_pil
from ui.services import preprocess_upload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--checkpoint",
        default="models/best/oncolens_resnet50_best.pt",
    )
    parser.add_argument(
        "--arch",
        default=config.DEFAULT_MODEL,
        choices=config.SUPPORTED_MODELS,
    )
    parser.add_argument(
        "--no-clahe",
        action="store_true",
        help="Disable CLAHE during preprocessing",
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    checkpoint = Path(args.checkpoint)

    if not image_path.is_absolute():
        image_path = ROOT / image_path
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    with Image.open(image_path) as source:
        raw_image = source.convert("RGB")

    processed = preprocess_upload(
        raw_image,
        use_clahe=not args.no_clahe,
    )

    model = load_model(
        str(checkpoint),
        architecture=args.arch,
        device=device,
    )

    model.eval()
    results = []

    for run_number in range(2):
        with torch.no_grad():
            _, confidence, probabilities = predict_from_pil(
                processed,
                model,
                device,
            )

        probabilities = np.asarray(
            probabilities,
            dtype=np.float64,
        )

        if (
            probabilities.shape != (2,)
            or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or np.any(probabilities > 1)
            or not np.isclose(
                probabilities.sum(), 1.0, atol=1e-4
            )
        ):
            raise ValueError(
                f"Invalid probabilities on run {run_number + 1}: "
                f"{probabilities}"
            )

        results.append(probabilities)

        print(f"\nRun {run_number + 1}")
        print(f"Benign probability:    {probabilities[0]:.6f}")
        print(f"Malignant probability: {probabilities[1]:.6f}")
        print(f"Predicted class:       {config.CLASS_NAMES[int(probabilities.argmax())]}")
        print(f"Confidence:            {confidence:.6f}")

    difference = np.max(np.abs(results[0] - results[1]))

    print("\nRepeatability check")
    print(f"Maximum probability difference: {difference:.10f}")
    print(f"Same predicted class: {results[0].argmax() == results[1].argmax()}")
    print(f"Probabilities consistent: {np.allclose(results[0], results[1], atol=1e-6)}")
    print("\nNote: Repeatability does not establish model accuracy.")


if __name__ == "__main__":
    main()
