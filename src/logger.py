"""
logger.py

Logging utilities for OncoLens AI.

Features
--------
- TensorBoard logging
- Save training history
- Save model checkpoints
- Save best model
- Save training summary

Author : Priyanka
Project : OncoLens AI
"""

from pathlib import Path

import pandas as pd
import torch
from torch.utils.tensorboard import SummaryWriter
from torch import nn
import config

from utils import (
    save_dataframe,
    save_text,
    get_timestamp
)


class TrainingLogger:
    """
    Logger class for training, TensorBoard,
    checkpoints, and result files.
    """

    def __init__(

        self,

        log_dir=config.TENSORBOARD_DIR,

        results_dir=config.RESULTS_DIR,

        model_dir=config.MODEL_DIR

    ):

        # ==========================================
        # TensorBoard
        # ==========================================

        self.writer = SummaryWriter(log_dir)

        # ==========================================
        # Directories
        # ==========================================

        self.results_dir = Path(results_dir)

        self.model_dir = Path(model_dir)

        self.results_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.model_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # =====================================================
    # TensorBoard
    # =====================================================

    def log_epoch(

        self,

        epoch,

        train_loss,

        val_loss,

        train_acc,

        val_acc

    ):
        """
        Log one training epoch to TensorBoard.
        """

        self.writer.add_scalar(
            "Loss/Train",
            train_loss,
            epoch
        )

        self.writer.add_scalar(
            "Loss/Validation",
            val_loss,
            epoch
        )

        self.writer.add_scalar(
            "Accuracy/Train",
            train_acc,
            epoch
        )

        self.writer.add_scalar(
            "Accuracy/Validation",
            val_acc,
            epoch
        )

    # =====================================================
    # Training History
    # =====================================================

    def save_history(
        self, 
        history:dict,
    ):
        """
        Save training history CSV.
        """

        history_df = pd.DataFrame(history)

        history_path = Path(config.HISTORY_DIR)

        history_path.mkdir(
            parents=True,
            exist_ok=True
        )

        save_dataframe(

            history_df,

            history_path / "training_history.csv"

        )

        print(
            f"📊 Training history saved to {history_path}"
        )

    # =====================================================
    # Training Summary
    # =====================================================

    def save_training_summary(self, summary_text):
        """
        Save training summary.
        """

        metrics_path = Path(config.METRIC_DIR)

        metrics_path.mkdir(
            parents=True,
            exist_ok=True
        )

        summary = (
            f"Generated : {get_timestamp()}\n\n"
            + summary_text
        )

        save_text(

            metrics_path / "training_summary.txt",

            summary

        )

        print(
            f"📝 Training summary saved to {metrics_path}"
        )

    # =====================================================
    # Checkpoint
    # =====================================================

    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        best_val_loss: float,
        architecture: str,
    ):
        """
        Save complete training checkpoint.
        """

        checkpoint_dir = Path(config.CHECKPOINT_DIR)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"

        torch.save(

             {

                 "epoch": epoch,
               
                 "architecture": architecture,

                 "model_state_dict": model.state_dict(),

                 "optimizer_state_dict": optimizer.state_dict(),

                 "best_val_loss": best_val_loss,

             },

             checkpoint_path,

        )

        print(f"💾 Checkpoint saved: {checkpoint_path}")


    def save_best_model(
        self,
        model: nn.Module,
        architecture: str,
    ):
        """
        Save best model.
        """

        best_dir = Path(config.BEST_MODEL_DIR)

        best_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        model_path = (

            best_dir

            / f"oncolens_{architecture}_best.pt"

        )

        torch.save(
            model.state_dict(),
            model_path,
        )

        print(
            f"🏆 Best model saved : {model_path}"
        )

    # =====================================================
    # Close TensorBoard
    # =====================================================

    def close(self):
        """
        Close TensorBoard writer.
        """

        if self.writer is not None:

            self.writer.close()

            print("✅ TensorBoard logger closed.")