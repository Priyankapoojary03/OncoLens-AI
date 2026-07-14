"""Dataset and DataLoader utilities for OncoLens AI."""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import config


SPLIT_DIR = Path("data/splits")


def get_transforms(train=True):
    if train:
        return transforms.Compose([
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.RandomResizedCrop(config.IMG_SIZE, scale=(0.9, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
        ])

    return transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])


class CystUltrasoundDataset(Dataset):
    def __init__(self, split, train=False):
        self.data = pd.read_csv(SPLIT_DIR / f"{split}.csv")
        self.transform = get_transforms(train)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        with Image.open(row["path"]) as img:
            image = self.transform(img.convert("RGB"))

        return image, int(row["label"])


def get_dataloaders(batch_size=config.BATCH_SIZE, **kwargs):
    train_data = CystUltrasoundDataset("train", train=True)
    val_data = CystUltrasoundDataset("validation")
    test_data = CystUltrasoundDataset("test")

    def loader(data, shuffle=False):
        return DataLoader(
            data,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=config.NUM_WORKERS,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=config.NUM_WORKERS > 0,
        )

    print(f"Training Images   : {len(train_data)}")
    print(f"Validation Images : {len(val_data)}")
    print(f"Testing Images    : {len(test_data)}")

    return (
        loader(train_data, True),
        loader(val_data),
        loader(test_data),
        pd.concat([
            train_data.data["label"],
            val_data.data["label"],
            test_data.data["label"],
        ]).to_numpy(),
    )
