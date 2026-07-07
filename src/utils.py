"""
utils.py

Common utility functions for OncoLens AI.

Author : Priyanka
Project : OncoLens AI
"""

from datetime import datetime
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch

import config


# ==========================================================
# Random Seed
# ==========================================================

def set_seed(seed: int = config.SEED):
    """
    Set random seed for reproducibility.
    """

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)

        torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.deterministic = True

        torch.backends.cudnn.benchmark = False


# ==========================================================
# Create Project Directories
# ==========================================================

def create_directories():
    """
    Create all required project directories.
    """

    directories = [

        config.MODEL_DIR,

        config.BEST_MODEL_DIR,

        config.CHECKPOINT_DIR,

        config.EXPORTED_MODEL_DIR,

        config.RESULTS_DIR,

        config.GRAPH_DIR,

        config.METRIC_DIR,

        config.HISTORY_DIR,

        config.HEATMAP_DIR,

        config.PREDICTION_DIR,

        config.REPORT_DIR,

        config.RUNS_DIR,

    ]

    for directory in directories:

        Path(directory).mkdir(

            parents=True,

            exist_ok=True

        )


# ==========================================================
# Save DataFrame
# ==========================================================

def save_dataframe(
    dataframe: pd.DataFrame,
    filepath
):
    """
    Save a DataFrame as CSV.
    """

    filepath = Path(filepath)

    filepath.parent.mkdir(

        parents=True,

        exist_ok=True

    )

    dataframe.to_csv(

        filepath,

        index=False

    )


# ==========================================================
# Save Text
# ==========================================================

def save_text(
    filepath,
    text,
):
    """
    Save text to a file.
    """

    filepath = Path(filepath)

    filepath.parent.mkdir(

        parents=True,

        exist_ok=True

    )

    with open(

        filepath,

        "w",

        encoding=config.FILE_ENCODING

    ) as file:

        file.write(text)


# ==========================================================
# Device
# ==========================================================

def get_device():
    """
    Return CUDA device if available,
    otherwise CPU.
    """

    device = torch.device(

        "cuda"

        if torch.cuda.is_available()

        else "cpu"

    )

    print(f"\nUsing Device : {device}\n")

    return device


# ==========================================================
# Time Formatter
# ==========================================================

def format_time(seconds):
    """
    Convert seconds into minutes and seconds.
    """

    minutes = int(seconds // 60)

    remaining_seconds = int(seconds % 60)

    return f"{minutes} min {remaining_seconds} sec"


# ==========================================================
# Parameter Counter
# ==========================================================

def count_parameters(model):
    """
    Count trainable parameters.
    """

    return sum(

        parameter.numel()

        for parameter in model.parameters()

        if parameter.requires_grad

    )


# ==========================================================
# Timestamp
# ==========================================================

def get_timestamp():
    """
    Return current date and time.
    """

    return datetime.now().strftime(

        "%Y-%m-%d %H:%M:%S"

    )


# ==========================================================
# Separator
# ==========================================================

def print_separator(
    character="=",
    length=70,
):
    """
    Print a separator line.
    """

    print(character * length)


# ==========================================================
# Public API
# ==========================================================

__all__ = [

    "set_seed",

    "create_directories",

    "save_dataframe",

    "save_text",

    "format_time",

    "get_device",

    "count_parameters",

    "get_timestamp",

    "print_separator",

]