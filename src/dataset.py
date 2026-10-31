
"""
Dataset and DataLoader utilities for OncoLens AI.

Uses fixed train, validation, and test manifests.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import config


SPLIT_DIR = Path("data/splits")


def get_transforms(train=True):
    """Return image transformations for training or evaluation."""

    common = [
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            config.IMAGENET_MEAN,
            config.IMAGENET_STD,
        ),
    ]

    if not train:
        return transforms.Compose(common)

    return transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
        ),
        transforms.RandomResizedCrop(
            config.IMG_SIZE,
            scale=(0.9, 1.0),
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            config.IMAGENET_MEAN,
            config.IMAGENET_STD,
        ),
    ])


class CystUltrasoundDataset(Dataset):
    """Dataset for ultrasound images using a CSV manifest."""

    def __init__(self, manifest_path, transform=None):
        self.data = pd.read_csv(manifest_path)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        image_path = Path(row["path"])

        if not image_path.is_absolute():
            image_path = Path.cwd() / image_path

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, int(row["label"])

    def get_labels(self):
        return self.data["label"].to_numpy(dtype=np.int64)


def get_dataloaders(
    processed_dir=config.PROCESSED_DATA_DIR,
    batch_size=config.BATCH_SIZE,
    val_split=config.VALIDATION_SPLIT,
    test_split=config.TEST_SPLIT,
    seed=config.SEED,
):
    """Create DataLoaders from fixed dataset manifests."""

    datasets = {
        "train": CystUltrasoundDataset(
            SPLIT_DIR / "train.csv",
            get_transforms(True),
        ),
        "val": CystUltrasoundDataset(
            SPLIT_DIR / "validation.csv",
            get_transforms(False),
        ),
        "test": CystUltrasoundDataset(
            SPLIT_DIR / "test.csv",
            get_transforms(False),
        ),
    }

    loaders = {
        name: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=config.NUM_WORKERS,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=config.NUM_WORKERS > 0,
        )
        for name, dataset in datasets.items()
    }

    labels = np.concatenate([
        dataset.get_labels()
        for dataset in datasets.values()
    ])

    print(f"Training Images   : {len(datasets['train'])}")
    print(f"Validation Images : {len(datasets['val'])}")
    print(f"Testing Images    : {len(datasets['test'])}")

    return (
        loaders["train"],
        loaders["val"],
        loaders["test"],
        labels,
    )
