"""Analysis and report services bridging Streamlit UI to backend modules."""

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
from inference import default_checkpoint, load_model, predict_from_pil
from preprocess import preprocess_image
from report import ReportGenerator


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
    architecture: str = config.DEFAULT_MODEL
    device: str = "cpu"
    metadata: dict[str, Any] = field(default_factory=dict)


def resolve_path(path_str: str, project_root: Path) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return project_root / path


def get_torch_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource(show_spinner="Loading model weights…")
def load_cached_model(checkpoint: str, architecture: str) -> torch.nn.Module:
    device = get_torch_device()
    return load_model(checkpoint, architecture=architecture, device=device)


def preprocess_upload(image: Image.Image, use_clahe: bool) -> Image.Image:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        image.convert("RGB").save(tmp.name)
        tmp_path = tmp.name
    processed = preprocess_image(tmp_path, use_clahe=use_clahe)
    return Image.fromarray(processed)


def generate_gradcam_overlay(
    pil_image: Image.Image,
    model: torch.nn.Module,
    architecture: str,
) -> np.ndarray:
    device = next(model.parameters()).device
    transform = get_transforms(train=False)
    input_tensor = transform(pil_image).unsqueeze(0).to(device)

    target_layer = get_target_layer(model, architecture)
    cam = GradCAM(model=model, target_layers=[target_layer])
    grayscale_cam = cam(input_tensor=input_tensor)[0]

    rgb_img = np.array(
        pil_image.resize((config.IMG_SIZE, config.IMG_SIZE))
    ).astype(np.float32) / 255.0
    return show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)


def save_image(image: Image.Image | np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(image, Image.Image):
        image.save(path)
    else:
        cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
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
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint}\n"
            f"Train a model with `python src/train.py` or update the checkpoint path."
        )

    device = get_torch_device()
    pil_processed = preprocess_upload(raw_image, use_clahe=use_clahe)
    model = load_cached_model(str(checkpoint), architecture)
    pred_idx, confidence, probs = predict_from_pil(pil_processed, model)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_id = "".join(c if c.isalnum() else "_" for c in patient_id) or "patient"
    base_name = f"{safe_id}_{timestamp}"

    pred_dir = project_root / config.PREDICTION_DIR
    heatmap_dir = project_root / config.HEATMAP_DIR

    raw_path = save_image(raw_image, pred_dir / f"{base_name}_original.png")
    processed_path = save_image(pil_processed, pred_dir / f"{base_name}_processed.png")

    gradcam_overlay = None
    heatmap_path = None
    if generate_gradcam:
        gradcam_overlay = generate_gradcam_overlay(pil_processed, model, architecture)
        heatmap_path = save_image(gradcam_overlay, heatmap_dir / f"{base_name}_gradcam.png")

    return AnalysisResult(
        prediction_index=pred_idx,
        prediction_label=config.CLASS_NAMES[pred_idx],
        confidence=float(confidence),
        prob_benign=float(probs[0]),
        prob_malignant=float(probs[1]),
        is_malignant=pred_idx == 1,
        preprocessed_image=pil_processed,
        gradcam_overlay=gradcam_overlay,
        raw_image_path=raw_path,
        processed_image_path=processed_path,
        heatmap_path=heatmap_path,
        architecture=architecture,
        device=str(device),
    )


def generate_pdf_report(
    result: AnalysisResult,
    patient_id: str,
    project_root: Path,
) -> Path:
    report_gen = ReportGenerator(report_dir=str(project_root / config.REPORT_DIR))
    filename = f"oncolens_report_{patient_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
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


def default_checkpoint_path(architecture: str, project_root: Path) -> Path:
    ckpt = default_checkpoint(architecture=architecture)
    if ckpt:
        return project_root / ckpt if not ckpt.is_absolute() else ckpt
    return project_root / config.BEST_MODEL_DIR / f"oncolens_{architecture}_best.pt"
