"""
preprocess.py

Ultrasound image preprocessing for OncoLens AI.

Features
--------
- Speckle noise reduction
- CLAHE contrast enhancement
- Resize images
- Convert grayscale to RGB
- Batch preprocessing

Author : Priyanka
Project : OncoLens AI
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

import config

from utils import print_separator


# ==========================================================
# CLAHE
# ==========================================================

def apply_clahe(
    image,
    clip_limit=2.0,
    tile_grid=(8, 8)
):
    """
    Improve ultrasound contrast using CLAHE.
    """

    clahe = cv2.createCLAHE(

        clipLimit=clip_limit,

        tileGridSize=tile_grid

    )

    return clahe.apply(image)


# ==========================================================
# Speckle Noise Removal
# ==========================================================

def denoise_speckle(image):
    """
    Remove speckle noise using Median Blur.
    """

    return cv2.medianBlur(

        image,

        3

    )


# ==========================================================
# Preprocess One Image
# ==========================================================

def preprocess_image(

    image_path,

    size=config.IMG_SIZE,

    use_clahe=True

):
    """
    Preprocess a single ultrasound image.
    """

    image = cv2.imread(

        str(image_path),

        cv2.IMREAD_GRAYSCALE

    )

    if image is None:

        raise ValueError(

            f"Unable to read image:\n{image_path}"

        )

    image = denoise_speckle(image)

    if use_clahe:

        image = apply_clahe(image)

    image = cv2.resize(

        image,

        (size, size),

        interpolation=cv2.INTER_AREA

    )

    image = cv2.cvtColor(

        image,

        cv2.COLOR_GRAY2RGB

    )

    return image


# ==========================================================
# Process Dataset
# ==========================================================

def process_directory(

    input_dir=config.RAW_DATA_DIR,

    output_dir=config.PROCESSED_DATA_DIR,

    use_clahe=True

):

    input_dir = Path(input_dir)

    output_dir = Path(output_dir)

    if not input_dir.exists():

        raise FileNotFoundError(

            f"\nInput directory not found:\n{input_dir}"

        )

    classes = [

        folder

        for folder in input_dir.iterdir()

        if folder.is_dir()

    ]

    if len(classes) == 0:

        raise FileNotFoundError(

            f"No class folders found in:\n{input_dir}"

        )

    total_processed = 0

    total_skipped = 0

    print_separator()

    print("OncoLens AI Dataset Preprocessing")

    print_separator()

    for class_dir in classes:

        print(f"\nProcessing class: {class_dir.name}")

        output_class = output_dir / class_dir.name

        output_class.mkdir(

            parents=True,

            exist_ok=True

        )

        image_files = []

        for extension in config.IMAGE_EXTENSIONS:

            image_files.extend(

                class_dir.glob(f"*{extension}")

            )

        image_files = [

            image

            for image in image_files

            if "_mask" not in image.stem.lower()

        ]

        print(

            f"Images Found : {len(image_files)}"

        )

        for image_path in tqdm(

            image_files,

            desc=class_dir.name

        ):

            try:

                processed = preprocess_image(

                    image_path,

                    use_clahe=use_clahe

                )

                output_path = (

                    output_class

                    / f"{image_path.stem}.png"

                )

                cv2.imwrite(

                    str(output_path),

                    cv2.cvtColor(

                        processed,

                        cv2.COLOR_RGB2BGR

                    )

                )

                total_processed += 1

            except Exception as error:

                print(

                    f"Skipped {image_path.name}"

                )

                print(error)

                total_skipped += 1

    print_separator()

    print("Preprocessing Completed")

    print_separator()

    print(f"Processed Images : {total_processed}")

    print(f"Skipped Images   : {total_skipped}")

    print(f"Saved To         : {output_dir}")

    print_separator()


# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(

        description="Preprocess BUSI Dataset"

    )

    parser.add_argument(

        "--input",

        default=config.RAW_DATA_DIR,

        help="Input dataset directory"

    )

    parser.add_argument(

        "--output",

        default=config.PROCESSED_DATA_DIR,

        help="Output directory"

    )

    parser.add_argument(

        "--no-clahe",

        action="store_true",

        help="Disable CLAHE"

    )

    args = parser.parse_args()

    process_directory(

        input_dir=args.input,

        output_dir=args.output,

        use_clahe=not args.no_clahe

    )