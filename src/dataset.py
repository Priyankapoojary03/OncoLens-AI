"""
dataset.py

PyTorch Dataset and DataLoader utilities for OncoLens AI.
"""

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from PIL import Image

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.model_selection import train_test_split

import config

# ==========================================================
# Class Mapping
# ==========================================================

CLASS_MAP = {
    class_name.lower(): idx
    for idx, class_name in enumerate(config.CLASS_NAMES)
}


# ==========================================================
# Data Augmentation
# ==========================================================

def get_transforms(train: bool = True):

    if train:

        return transforms.Compose([

            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),

            transforms.RandomHorizontalFlip(p=0.5),

            transforms.RandomRotation(15),

            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15
            ),

            transforms.RandomResizedCrop(
                config.IMG_SIZE,
                scale=(0.9, 1.0)
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                config.IMAGENET_MEAN,
                config.IMAGENET_STD
            )

        ])

    return transforms.Compose([

        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),

        transforms.ToTensor(),

        transforms.Normalize(
            config.IMAGENET_MEAN,
            config.IMAGENET_STD
        )

    ])


# ==========================================================
# Dataset
# ==========================================================

class CystUltrasoundDataset(Dataset):

    def __init__(
        self,
        root_dir: str,
        transform: Optional[Callable] = None,
        class_map: dict = CLASS_MAP
    ):


        self.root_dir = Path(root_dir)

        self.transform = transform

        self.class_map = class_map

        self.samples = []


        for class_name, label in self.class_map.items():

            class_dir = self.root_dir / class_name

            if not class_dir.exists():
                continue

            for extension in config.IMAGE_EXTENSIONS:

                for img_path in class_dir.glob(f"*{extension}"):

                    self.samples.append((img_path, label))

        if len(self.samples) == 0:

            raise FileNotFoundError(

                f"No images found in {self.root_dir}\n"

                f"Expected folders: {list(self.class_map.keys())}"

            )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        img_path, label = self.samples[index]

        with Image.open(img_path) as img:

            image = img.convert("RGB")

        if self.transform:

            image = self.transform(image)

        return image, label

    def get_labels(self):

        return np.array(

            [label for _, label in self.samples]

        )


# ==========================================================
# DataLoaders
# ==========================================================

def get_dataloaders(

    processed_dir=config.PROCESSED_DATA_DIR,

    batch_size=config.BATCH_SIZE,

    val_split=config.VALIDATION_SPLIT,

    seed=config.SEED

):

    full_dataset = CystUltrasoundDataset(

        processed_dir,

        transform=None

    )

    labels = full_dataset.get_labels()

    indices = np.arange(len(full_dataset))

    train_idx, val_idx = train_test_split(

        indices,

        test_size=val_split,

        stratify=labels,

        random_state=seed

    )

    train_dataset = CystUltrasoundDataset(

        processed_dir,

        transform=get_transforms(train=True)

    )

    val_dataset = CystUltrasoundDataset(

        processed_dir,

        transform=get_transforms(train=False)

    )

    train_subset = torch.utils.data.Subset(

        train_dataset,

        train_idx

    )

    val_subset = torch.utils.data.Subset(

        val_dataset,

        val_idx

    )

    train_loader = DataLoader(

        train_subset,

        batch_size=batch_size,

        shuffle=True,

        num_workers=config.NUM_WORKERS,

        pin_memory=torch.cuda.is_available(),

        persistent_workers=config.NUM_WORKERS > 0

    )

    val_loader = DataLoader(

        val_subset,

        batch_size=batch_size,

        shuffle=False,

        num_workers=config.NUM_WORKERS,

        pin_memory=torch.cuda.is_available(),

        persistent_workers=config.NUM_WORKERS > 0

    )

    return train_loader, val_loader, labels