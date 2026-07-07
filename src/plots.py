"""
plots.py

Utility functions for plotting training results.

Author : Priyanka
Project : OncoLens AI
"""

from pathlib import Path

import matplotlib.pyplot as plt

import config


# ==========================================================
# Create Graph Directory
# ==========================================================

def create_graph_directory(save_dir):

    save_dir = Path(save_dir)

    save_dir.mkdir(

        parents=True,

        exist_ok=True

    )

    return save_dir


# ==========================================================
# Accuracy Curve
# ==========================================================

def plot_accuracy(

    history,

    save_dir=config.GRAPH_DIR

):
    """
    Plot training and validation accuracy.
    """

    if "train_acc" not in history or "val_acc" not in history:

        raise ValueError(

            "History dictionary must contain "

            "'train_acc' and 'val_acc'."

        )

    save_dir = create_graph_directory(save_dir)

    plt.figure(figsize=(8, 6))

    plt.plot(

        history["train_acc"],

        marker="o",

        linewidth=2,

        label="Training Accuracy"

    )

    plt.plot(

        history["val_acc"],

        marker="s",

        linewidth=2,

        label="Validation Accuracy"

    )

    plt.title(

        "Training vs Validation Accuracy",

        fontsize=14

    )

    plt.xlabel("Epoch")

    plt.ylabel("Accuracy")

    plt.grid(

        True,

        linestyle="--",

        alpha=0.5

    )

    plt.legend()

    plt.tight_layout()

    output_path = (

        save_dir /

        "accuracy_curve.png"

    )

    plt.savefig(

        output_path,

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()

    print(

        f"📈 Accuracy graph saved : {output_path}"

    )

    return output_path


# ==========================================================
# Loss Curve
# ==========================================================

def plot_loss(

    history,

    save_dir=config.GRAPH_DIR

):
    """
    Plot training and validation loss.
    """

    if "train_loss" not in history or "val_loss" not in history:

        raise ValueError(

            "History dictionary must contain "

            "'train_loss' and 'val_loss'."

        )

    save_dir = create_graph_directory(save_dir)

    plt.figure(figsize=(8, 6))

    plt.plot(

        history["train_loss"],

        marker="o",

        linewidth=2,

        label="Training Loss"

    )

    plt.plot(

        history["val_loss"],

        marker="s",

        linewidth=2,

        label="Validation Loss"

    )

    plt.title(

        "Training vs Validation Loss",

        fontsize=14

    )

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.grid(

        True,

        linestyle="--",

        alpha=0.5

    )

    plt.legend()

    plt.tight_layout()

    output_path = (

        save_dir /

        "loss_curve.png"

    )

    plt.savefig(

        output_path,

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()

    print(

        f"📉 Loss graph saved : {output_path}"

    )

    return output_path


# ==========================================================
# Combined Graphs
# ==========================================================

def plot_training_history(

    history,

    save_dir=config.GRAPH_DIR

):
    """
    Generate all training graphs.
    """

    accuracy_path = plot_accuracy(

        history,

        save_dir

    )

    loss_path = plot_loss(

        history,

        save_dir

    )

    return {

        "accuracy_curve": accuracy_path,

        "loss_curve": loss_path

    }