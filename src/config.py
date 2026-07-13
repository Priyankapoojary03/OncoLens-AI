"""
config.py

Central configuration file for OncoLens AI.

Author : Priyanka
Project: OncoLens AI
Version: 1.0
"""

# ==========================================================
# Project Information
# ==========================================================

PROJECT_NAME = "OncoLens AI"
VERSION = "1.0"
AUTHOR = "Priyanka"

# ==========================================================
# Dataset Configuration
# ==========================================================

IMG_SIZE = 224
NUM_CLASSES = 2

CLASS_NAMES = [
    "Benign",
    "Malignant"
]

IMAGE_EXTENSIONS = [
    ".png",
    ".jpg",
    ".jpeg"
]

# ImageNet normalization values
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ==========================================================
# Model Configuration
# ==========================================================

DEFAULT_MODEL = "resnet50"

SUPPORTED_MODELS = [
    "resnet50",
    "efficientnet_b0",
    "densenet121"
]

FREEZE_BACKBONE = True

# ==========================================================
# Training Configuration
# ==========================================================

BATCH_SIZE = 16

EPOCHS = 30

LEARNING_RATE = 1e-4

VALIDATION_SPLIT = 0.15

TEST_SPLIT = 0.15

UNFREEZE_EPOCH = 10

PATIENCE = 7

CHECKPOINT_INTERVAL = 5

NUM_WORKERS = 0

SEED = 42

# ==========================================================
# Device Configuration
# ==========================================================

# Automatically selects CUDA if available, otherwise CPU.
DEVICE = "auto"

# ==========================================================
# Dataset Paths
# ==========================================================

RAW_DATA_DIR = "data/raw"

PROCESSED_DATA_DIR = "data/processed"

# ==========================================================
# Model Paths
# ==========================================================

MODEL_DIR = "models"

BEST_MODEL_DIR = "models/best"

CHECKPOINT_DIR = "models/checkpoints"

EXPORTED_MODEL_DIR = "models/exported"

# ==========================================================
# Results Paths
# ==========================================================

RESULTS_DIR = "results"

GRAPH_DIR = "results/graphs"

METRIC_DIR = "results/metrics"

HISTORY_DIR = "results/history"

HEATMAP_DIR = "results/heatmaps"

PREDICTION_DIR = "results/predictions"

# ==========================================================
# Reports
# ==========================================================

REPORT_DIR = "reports"

# ==========================================================
# TensorBoard
# ==========================================================

RUNS_DIR = "runs"

TENSORBOARD_DIR = "runs/oncolens"

# ==========================================================
# General Settings
# ==========================================================

FILE_ENCODING = "utf-8"

SAVE_BEST_ONLY = True