"""
model.py

Transfer Learning Models for OncoLens AI.

Supported Models
----------------
- ResNet50
- EfficientNet-B0
- DenseNet121

Author : Priyanka
Project : OncoLens AI
"""

import torch.nn as nn
from torchvision import models

import config


# ==========================================================
# Freeze Backbone
# ==========================================================

def freeze_model_backbone(model):
    """
    Freeze all backbone parameters.
    """
    for parameter in model.parameters():
        parameter.requires_grad = False


# ==========================================================
# Unfreeze Last N Layers
# ==========================================================

def unfreeze_last_n_layers(model, n=20):
    """
    Unfreeze the last N parameter tensors for fine-tuning.
    """

    parameters = list(model.parameters())

    for parameter in parameters[-n:]:
        parameter.requires_grad = True


# ==========================================================
# Count Trainable Parameters
# ==========================================================

def count_trainable_parameters(model):
    """
    Count trainable parameters.
    """

    return sum(

        parameter.numel()

        for parameter in model.parameters()

        if parameter.requires_grad

    )


# ==========================================================
# Model Summary
# ==========================================================

def model_summary(model):
    """
    Return model statistics.
    """

    total_parameters = sum(

        parameter.numel()

        for parameter in model.parameters()

    )

    trainable_parameters = sum(

        parameter.numel()

        for parameter in model.parameters()

        if parameter.requires_grad

    )

    return {

        "Total Parameters": total_parameters,

        "Trainable Parameters": trainable_parameters,

        "Frozen Parameters":
            total_parameters - trainable_parameters

    }


# ==========================================================
# Model Factory
# ==========================================================

def get_model(
    architecture=config.DEFAULT_MODEL,
    num_classes=config.NUM_CLASSES,
    freeze_backbone=config.FREEZE_BACKBONE,
):
    """
    Returns a transfer learning model.

    Parameters
    ----------
    architecture : str
        resnet50 | efficientnet_b0 | densenet121

    num_classes : int

    freeze_backbone : bool
        Freeze pretrained feature extractor.
    """

    architecture = architecture.lower()

    if architecture not in config.SUPPORTED_MODELS:

        raise ValueError(

            f"\nUnsupported architecture: {architecture}\n"

            f"Supported models:\n"

            f"{config.SUPPORTED_MODELS}"

        )

    # ======================================================
    # ResNet50
    # ======================================================

    if architecture == "resnet50":

        model = models.resnet50(

            weights=models.ResNet50_Weights.IMAGENET1K_V2

        )

        if freeze_backbone:
            freeze_model_backbone(model)

        in_features = model.fc.in_features

        model.fc = nn.Sequential(

            nn.Dropout(0.30),

            nn.Linear(

                in_features,

                num_classes

            )

        )

    # ======================================================
    # EfficientNet-B0
    # ======================================================

    elif architecture == "efficientnet_b0":

        model = models.efficientnet_b0(

            weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1

        )

        if freeze_backbone:
            freeze_model_backbone(model)

        in_features = model.classifier[1].in_features

        model.classifier = nn.Sequential(

            nn.Dropout(0.30),

            nn.Linear(

                in_features,

                num_classes

            )

        )

    # ======================================================
    # DenseNet121
    # ======================================================

    elif architecture == "densenet121":

        model = models.densenet121(

            weights=models.DenseNet121_Weights.IMAGENET1K_V1

        )

        if freeze_backbone:
            freeze_model_backbone(model)

        in_features = model.classifier.in_features

        model.classifier = nn.Sequential(

            nn.Dropout(0.30),

            nn.Linear(

                in_features,

                num_classes

            )

        )

    return model


# ==========================================================
# Test
# ==========================================================

if __name__ == "__main__":

    print("=" * 60)

    print("OncoLens AI Model Test")

    print("=" * 60)

    model = get_model()

    summary = model_summary(model)

    print()

    for key, value in summary.items():

        print(f"{key:<25}: {value:,}")

    print()

    print(

        f"Trainable Parameters : "

        f"{count_trainable_parameters(model):,}"

    )

    print()

    print("Model created successfully.")