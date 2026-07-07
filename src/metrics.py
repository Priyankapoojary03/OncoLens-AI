"""
metrics.py

Evaluation metrics for OncoLens AI.

Author : Priyanka
Project : OncoLens AI
"""

from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    auc,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

import config
from utils import save_text


class MetricsCalculator:
    """
    Calculate and save evaluation metrics.
    """

    def __init__(self, results_dir=config.METRIC_DIR):

        self.results_dir = Path(results_dir)

        self.results_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # =====================================================
    # Calculate Metrics
    # =====================================================

    def calculate(
        self,
        y_true,
        y_pred,
        y_prob,
    ):

        metrics = {}

        metrics["Accuracy"] = accuracy_score(
            y_true,
            y_pred
        )

        metrics["Precision"] = precision_score(
            y_true,
            y_pred,
            zero_division=0
        )

        metrics["Recall"] = recall_score(
            y_true,
            y_pred,
            zero_division=0
        )

        metrics["F1 Score"] = f1_score(
            y_true,
            y_pred,
            zero_division=0
        )

        metrics["ROC AUC"] = roc_auc_score(
            y_true,
            y_prob
        )

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred
        ).ravel()

        metrics["Sensitivity"] = (
            tp / (tp + fn)
            if (tp + fn) > 0
            else 0.0
        )

        metrics["Specificity"] = (
            tn / (tn + fp)
            if (tn + fp) > 0
            else 0.0
        )

        return metrics

    # =====================================================
    # Classification Report
    # =====================================================

    def save_classification_report(
        self,
        y_true,
        y_pred,
    ):

        report = classification_report(

            y_true,

            y_pred,

            target_names=config.CLASS_NAMES,

            digits=4,

            zero_division=0

        )

        save_text(

            self.results_dir /
            "classification_report.txt",

            report

        )

    # =====================================================
    # Metrics Summary
    # =====================================================

    def save_metrics_summary(
        self,
        metrics,
    ):

        summary = ""

        for key, value in metrics.items():

            summary += f"{key:<15}: {value:.4f}\n"

        save_text(

            self.results_dir /
            "metrics_summary.txt",

            summary

        )

    # =====================================================
    # Confusion Matrix
    # =====================================================

    def plot_confusion_matrix(
        self,
        y_true,
        y_pred,
    ):

        cm = confusion_matrix(
            y_true,
            y_pred
        )

        disp = ConfusionMatrixDisplay(

            confusion_matrix=cm,

            display_labels=config.CLASS_NAMES

        )

        disp.plot(
            cmap="Blues",
            values_format="d"
        )

        plt.title("Confusion Matrix")

        plt.tight_layout()

        plt.savefig(

            self.results_dir /
            "confusion_matrix.png",

            dpi=300

        )

        plt.close()

    # =====================================================
    # ROC Curve
    # =====================================================

    def plot_roc_curve(
        self,
        y_true,
        y_prob,
    ):

        fpr, tpr, _ = roc_curve(
            y_true,
            y_prob
        )

        roc_auc = auc(
            fpr,
            tpr
        )

        plt.figure(figsize=(6, 6))

        plt.plot(

            fpr,

            tpr,

            linewidth=2,

            label=f"AUC = {roc_auc:.4f}"

        )

        plt.plot(
            [0, 1],
            [0, 1],
            "--"
        )

        plt.xlabel("False Positive Rate")

        plt.ylabel("True Positive Rate")

        plt.title("ROC Curve")

        plt.grid(True)

        plt.legend()

        plt.tight_layout()

        plt.savefig(

            self.results_dir /
            "roc_curve.png",

            dpi=300

        )

        plt.close()

    # =====================================================
    # Precision Recall Curve
    # =====================================================

    def plot_precision_recall_curve(
        self,
        y_true,
        y_prob,
    ):

        precision, recall, _ = precision_recall_curve(
            y_true,
            y_prob
        )

        pr_auc = auc(
            recall,
            precision
        )

        plt.figure(figsize=(6, 6))

        plt.plot(

            recall,

            precision,

            linewidth=2,

            label=f"AUC = {pr_auc:.4f}"

        )

        plt.xlabel("Recall")

        plt.ylabel("Precision")

        plt.title("Precision-Recall Curve")

        plt.grid(True)

        plt.legend()

        plt.tight_layout()

        plt.savefig(

            self.results_dir /
            "precision_recall_curve.png",

            dpi=300

        )

        plt.close()