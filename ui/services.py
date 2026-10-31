
"""
Analysis and report services bridging Streamlit UI to backend modules.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

import config
from dataset import get_transforms
from gradcam import get_target_layer
from inference import load_ensemble_models, predict_image
from preprocess import preprocess_image
from report import ReportGenerator


DECISION_THRESHOLD = 0.50
BORDERLINE_MARGIN = 0.05


@dataclass
class AnalysisResult:
    """Structured output from a single analysis run."""

    prediction_index: int
    prediction_label: str
    confidence: float
    prob_benign: float
    prob_malignant: float
    is_malignant: bool
    preprocessed_image: Image.Image

    gradcam_overlay: Optional[np.ndarray] = None
    raw_image_path: Optional[Path] = None
    processed_image_path: Optional[Path] = None
    heatmap_path: Optional[Path] = None
    pdf_path: Optional[Path] = None

    architecture: str = "Ensemble"
    device: str = "cpu"
    metadata: dict[str, Any] = field(default_factory=dict)

    is_borderline: bool = False
    decision_threshold: float = DECISION_THRESHOLD
    borderline_margin: float = BORDERLINE_MARGIN


def resolve_path(path_str: str, project_root: Path) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else project_root / path


def get_torch_device() -> torch.device:
    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


@st.cache_resource(show_spinner="Loading ensemble models...")
def load_cached_models():
    return load_ensemble_models()


def preprocess_upload(
    image: Image.Image,
    use_clahe: bool,
) -> Image.Image:

    tmp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".png",
            delete=False,
        ) as tmp:
            image.convert("RGB").save(tmp.name)
            tmp_path = tmp.name

        processed = preprocess_image(
            tmp_path,
            use_clahe=use_clahe,
        )

        return Image.fromarray(processed)

    finally:
        if tmp_path and Path(tmp_path).exists():
            Path(tmp_path).unlink()


def generate_gradcam_overlay(
    pil_image: Image.Image,
    model: torch.nn.Module,
    architecture: str = "resnet50",
) -> np.ndarray:

    device = next(model.parameters()).device

    input_tensor = (
        get_transforms(train=False)(pil_image)
        .unsqueeze(0)
        .to(device)
    )

    cam = GradCAM(
        model=model,
        target_layers=[
            get_target_layer(model, architecture)
        ],
    )

    grayscale_cam = cam(
        input_tensor=input_tensor
    )[0]

    rgb_img = (
        np.array(
            pil_image.resize(
                (config.IMG_SIZE, config.IMG_SIZE)
            )
        ).astype(np.float32)
        / 255.0
    )

    return show_cam_on_image(
        rgb_img,
        grayscale_cam,
        use_rgb=True,
    )


def save_image(
    image: Image.Image | np.ndarray,
    path: Path,
) -> Path:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if isinstance(image, Image.Image):
        image.save(path)
    else:
        cv2.imwrite(
            str(path),
            cv2.cvtColor(
                image,
                cv2.COLOR_RGB2BGR,
            ),
        )

    return path


def run_analysis(
    raw_image: Image.Image,
    checkpoint: Path,
    architecture: str,
    use_clahe: bool,
    generate_gradcam: bool,
    project_root: Path,
    patient_id: str = "UNKNOWN",
) -> AnalysisResult:

    device = get_torch_device()

    pil_processed = preprocess_upload(
        raw_image,
        use_clahe=use_clahe,
    )

    # Load the three-model ensemble.
    models = load_cached_models()

    # Centralized ensemble prediction.
    prediction = predict_image(
        pil_processed,
        models,
    )

    prob_benign = float(
        prediction["benign_probability"]
    )

    prob_malignant = float(
        prediction["malignant_probability"]
    )

    probabilities = np.array(
        [prob_benign, prob_malignant],
        dtype=np.float64,
    )

    if (
        probabilities.shape != (2,)
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
        or not np.isclose(
            probabilities.sum(),
            1.0,
            atol=1e-4,
        )
    ):
        raise ValueError(
            "Invalid ensemble probability output. "
            "Expected two probabilities between 0 and 1 "
            "that sum to 1."
        )

    pred_idx = int(np.argmax(probabilities))

    confidence = float(
        probabilities[pred_idx]
    )

    is_malignant = pred_idx == 1

    # Borderline decision indicator.
    threshold = float(
        prediction.get(
            "threshold",
            DECISION_THRESHOLD,
        )
    )

    is_borderline = (
        abs(prob_malignant - threshold)
        <= BORDERLINE_MARGIN
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    safe_id = "".join(
        c if c.isalnum() else "_"
        for c in patient_id
    ) or "patient"

    base_name = f"{safe_id}_{timestamp}"

    pred_dir = (
        project_root / config.PREDICTION_DIR
    )

    heatmap_dir = (
        project_root / config.HEATMAP_DIR
    )

    raw_path = save_image(
        raw_image,
        pred_dir / f"{base_name}_original.png",
    )

    processed_path = save_image(
        pil_processed,
        pred_dir / f"{base_name}_processed.png",
    )

    gradcam_overlay = None
    heatmap_path = None

    if generate_gradcam:

        # ResNet50 is used for ensemble Grad-CAM.
        gradcam_overlay = generate_gradcam_overlay(
            pil_processed,
            models["resnet50"],
            "resnet50",
        )

        heatmap_path = save_image(
            gradcam_overlay,
            heatmap_dir / f"{base_name}_gradcam.png",
        )

    return AnalysisResult(
        prediction_index=pred_idx,
        prediction_label=prediction["prediction"],
        confidence=confidence,
        prob_benign=prob_benign,
        prob_malignant=prob_malignant,
        is_malignant=is_malignant,
        preprocessed_image=pil_processed,
        gradcam_overlay=gradcam_overlay,
        raw_image_path=raw_path,
        processed_image_path=processed_path,
        heatmap_path=heatmap_path,
        architecture="Ensemble",
        device=str(device),
        is_borderline=is_borderline,
        decision_threshold=threshold,
        borderline_margin=BORDERLINE_MARGIN,
        metadata={
            "threshold": threshold,
            "model_probabilities": prediction.get(
                "model_probabilities",
                {},
            ),
        },
    )


def generate_pdf_report(
    result: AnalysisResult,
    patient_id: str,
    project_root: Path,
) -> Path:

    report_gen = ReportGenerator(
        report_dir=str(
            project_root / config.REPORT_DIR
        )
    )

    filename = (
        f"oncolens_report_{patient_id}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    )

    pdf_path = report_gen.generate(
        patient_id=patient_id,
        prediction=result.prediction_label,
        confidence=result.confidence,
        image_path=result.processed_image_path,
        heatmap_path=result.heatmap_path,
        filename=filename,
    )

    result.pdf_path = Path(pdf_path)

    return result.pdf_path


def default_checkpoint_path(
    architecture: str,
    project_root: Path,
) -> Path:

    return (
        project_root
        / config.BEST_MODEL_DIR
        / f"oncolens_{architecture}_best.pt"
    )
