"""Reusable Streamlit UI components for OncoLens AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

import config
from ui.services import AnalysisResult, default_checkpoint_path, resolve_path
from ui.state import clear_history, get_history, history_to_dataframe
from ui.styles import THEME, inject_styles
from utils import get_timestamp


CLINICAL_DISCLAIMER = (
    "Clinical Decision Support Tool — Not a Diagnostic Device. "
    "This AI-generated output is intended to assist qualified healthcare professionals "
    "and must not replace expert medical judgment, comprehensive clinical evaluation, "
    "or established diagnostic protocols. All findings require verification by a "
    "licensed radiologist or appropriate specialist."
)


def apply_theme() -> None:
    st.markdown(inject_styles(), unsafe_allow_html=True)


def render_header() -> None:
    st.markdown(
        f"""
        <div class="ol-header">
            <h1>{config.PROJECT_NAME}</h1>
            <p>Ultrasound Cyst Malignancy Classification · Clinical Decision Support System</p>
            <span class="ol-badge">v{config.VERSION} · CDS · For Healthcare Professionals</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    st.markdown(
        f'<div class="ol-disclaimer"><strong>⚕ Medical Disclaimer:</strong> {CLINICAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )


def render_sidebar_settings(project_root: Path) -> dict:
    """Render sidebar navigation and ensemble configuration."""

    with st.sidebar:
        st.markdown("## OncoLens AI")
        st.caption("Clinical Decision Support System")

        st.markdown("---")

        page = st.radio(
            "Navigation",
            [
                "Analysis Workstation",
                "Prediction History",
                "System Info",
            ],
        )

        st.markdown("---")
        st.markdown("### Ensemble Configuration")

        st.info(
            "Three-model weighted ensemble\n\n"
            "**ResNet50:** 60%\n\n"
            "**DenseNet121:** 20%\n\n"
            "**EfficientNet-B0:** 20%\n\n"
            "**Decision Threshold:** 0.52"
        )

        st.markdown("### Analysis Options")

        use_clahe = st.checkbox(
            "Apply CLAHE enhancement",
            value=True,
        )

        show_gradcam = st.checkbox(
            "Generate Grad-CAM explanation",
            value=True,
        )

        auto_pdf = st.checkbox(
            "Automatically generate PDF report",
            value=True,
        )

        st.markdown("---")

        st.caption(
            "Validated test performance\n\n"
            "Accuracy: 88.66%  •  ROC-AUC: 0.9291"
        )

    return {
        "page": page,
        "architecture": "ensemble",
        "checkpoint": None,
        "use_clahe": use_clahe,
        "show_gradcam": show_gradcam,
        "auto_pdf": auto_pdf,
    }



def render_patient_form() -> dict[str, Any]:
    st.markdown('<div class="ol-card"><div class="ol-card-title">Patient & Study Information</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        patient_id = st.text_input(
            "Patient ID *",
            placeholder="e.g. PT-2026-00142",
            help="Required for report generation and history tracking",
        )
        patient_name = st.text_input("Patient name", placeholder="Optional")

    with col2:
        age = st.number_input("Age", min_value=0, max_value=120, value=0, step=1)
        gender = st.selectbox("Gender", ["Not specified", "Female", "Male", "Other"])

    with col3:
        body_site = st.selectbox(
            "Anatomical site",
            ["Breast", "Thyroid", "Ovarian", "Other"],
        )
        study_date = st.date_input("Study date")

    referring = st.text_input("Referring physician", placeholder="Dr. ...")
    notes = st.text_area(
        "Clinical notes",
        placeholder="Presenting symptoms, prior imaging, relevant history…",
        height=80,
    )

    st.markdown("</div>", unsafe_allow_html=True)

    return {
        "patient_id": patient_id.strip(),
        "patient_name": patient_name.strip(),
        "age": age if age > 0 else None,
        "gender": gender,
        "body_site": body_site,
        "study_date": study_date,
        "referring_physician": referring.strip(),
        "clinical_notes": notes.strip(),
    }


def render_probability_bars(prob_benign: float, prob_malignant: float) -> None:
    benign_pct = prob_benign * 100
    mal_pct = prob_malignant * 100

    st.markdown(
        f"""
        <div class="ol-card">
            <div class="ol-card-title">Class Probabilities</div>
            <div class="ol-prob-row">
                <div class="ol-prob-label">
                    <span>Benign (Non-cancerous)</span>
                    <span>{benign_pct:.1f}%</span>
                </div>
                <div class="ol-prob-track">
                    <div class="ol-prob-fill-benign" style="width:{benign_pct:.1f}%"></div>
                </div>
            </div>
            <div class="ol-prob-row">
                <div class="ol-prob-label">
                    <span>Malignant (Cancerous)</span>
                    <span>{mal_pct:.1f}%</span>
                </div>
                <div class="ol-prob-track">
                    <div class="ol-prob-fill-malignant" style="width:{mal_pct:.1f}%"></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_card(result: AnalysisResult) -> None:
    is_mal = result.is_malignant
    css = "ol-prediction-malignant" if is_mal else "ol-prediction-benign"
    color = THEME["malignant"] if is_mal else THEME["benign"]
    status = "MALIGNANT SUSPICION" if is_mal else "BENIGN APPEARANCE"
    icon = "⚠" if is_mal else "✓"

    st.markdown(
        f"""
        <div class="{css}">
            <p class="ol-pred-label" style="color:{color}">{icon} {status}</p>
            <p class="ol-pred-conf" style="color:{color}">{result.confidence:.1%}</p>
            <p class="ol-pred-sub">
                AI Classification: <strong>{result.prediction_label}</strong> ·
                Model: {result.architecture} · Device: {result.device}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metrics_row(result: AnalysisResult, patient: dict[str, Any]) -> None:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Benign probability", f"{result.prob_benign:.1%}")
    with c2:
        st.metric("Malignant probability", f"{result.prob_malignant:.1%}")
    with c3:
        st.metric("Patient ID", patient.get("patient_id") or "—")
    with c4:
        st.metric("Anatomical site", patient.get("body_site", "—"))


def render_imaging_panel(
    raw_image,
    result: AnalysisResult,
    show_gradcam: bool,
) -> None:
    st.markdown('<div class="ol-card"><div class="ol-card-title">Imaging Review</div>', unsafe_allow_html=True)

    if show_gradcam and result.gradcam_overlay is not None:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.image(raw_image, caption="Original ultrasound", width="stretch")
        with c2:
            st.image(result.preprocessed_image, caption="Preprocessed (denoise + CLAHE)", width="stretch")
        with c3:
            st.image(
                result.gradcam_overlay,
                caption="Grad-CAM · AI attention map",
                width="stretch",
            )
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.image(raw_image, caption="Original ultrasound", width="stretch")
        with c2:
            st.image(result.preprocessed_image, caption="Preprocessed input", width="stretch")

    st.markdown("</div>", unsafe_allow_html=True)


def render_downloads(result: AnalysisResult) -> None:
    st.markdown('<div class="ol-card"><div class="ol-card-title">Export & Downloads</div>', unsafe_allow_html=True)

    cols = st.columns(4)

    if result.pdf_path and result.pdf_path.exists():
        with cols[0]:
            with open(result.pdf_path, "rb") as f:
                st.download_button(
                    "📄 PDF Report",
                    data=f.read(),
                    file_name=result.pdf_path.name,
                    mime="application/pdf",
                    width="stretch",
                )

    if result.processed_image_path and result.processed_image_path.exists():
        with cols[1]:
            with open(result.processed_image_path, "rb") as f:
                st.download_button(
                    "🖼 Processed image",
                    data=f.read(),
                    file_name=result.processed_image_path.name,
                    mime="image/png",
                    width="stretch",
                )

    if result.heatmap_path and result.heatmap_path.exists():
        with cols[2]:
            with open(result.heatmap_path, "rb") as f:
                st.download_button(
                    "🔥 Grad-CAM image",
                    data=f.read(),
                    file_name=result.heatmap_path.name,
                    mime="image/png",
                    width="stretch",
                )

    if result.raw_image_path and result.raw_image_path.exists():
        with cols[3]:
            with open(result.raw_image_path, "rb") as f:
                st.download_button(
                    "📥 Original image",
                    data=f.read(),
                    file_name=result.raw_image_path.name,
                    mime="image/png",
                    width="stretch",
                )

    st.markdown("</div>", unsafe_allow_html=True)


def render_clinical_recommendation(result: AnalysisResult) -> None:
    if result.is_malignant:
        text = (
            "The model indicates features associated with **malignancy**. "
            "Recommend correlation with BI-RADS / TI-RADS / O-RADS criteria, "
            "specialist review, and consideration of biopsy or follow-up imaging "
            "per institutional protocol."
        )
        st.warning(text)
    else:
        text = (
            "The model indicates features consistent with a **benign** appearance. "
            "Recommend routine follow-up per standard clinical guidelines. "
            "Clinical correlation remains essential."
        )
        st.success(text)


def render_history_page(project_root: Path) -> None:
    st.subheader("Prediction History")
    st.caption("Session-based log of analyses performed during this workstation session.")

    records = get_history()
    if not records:
        st.info("No predictions recorded yet. Run an analysis from the Workstation tab.")
        return

    df = history_to_dataframe(records)
    st.dataframe(df, width="stretch", hide_index=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download history (CSV)",
            data=csv_bytes,
            file_name="oncolens_prediction_history.csv",
            mime="text/csv",
            width="stretch",
        )

    with col2:
        if st.button("Clear session history", width="stretch"):
            clear_history()
            st.rerun()

    with col3:
        st.metric("Total records", len(records))


def render_system_info_page(project_root: Path, settings: dict[str, Any]) -> None:
    st.subheader("System Information")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="ol-card"><div class="ol-card-title">Application</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            | | |
            |---|---|
            | **Product** | {config.PROJECT_NAME} |
            | **Version** | {config.VERSION} |
            | **Author** | {config.AUTHOR} |
            | **Purpose** | Ultrasound cyst malignancy CDS |
            | **Classes** | {', '.join(config.CLASS_NAMES)} |
            | **Input size** | {config.IMG_SIZE}×{config.IMG_SIZE} px |
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="ol-card"><div class="ol-card-title">Active Configuration</div>', unsafe_allow_html=True)
        from ui.services import default_checkpoint_path

        if settings["architecture"] == "ensemble":

            resnet = default_checkpoint_path("resnet50", project_root)
            dense = default_checkpoint_path("densenet121", project_root)
            efficient = default_checkpoint_path("efficientnet_b0", project_root)

            st.markdown(
                f"""
                | | |
                |---|---|
                | **Architecture** | Weighted Ensemble |
                | **ResNet50** | {'✅' if resnet.exists() else '❌'} |
                | **DenseNet121** | {'✅' if dense.exists() else '❌'} |
                | **EfficientNet-B0** | {'✅' if efficient.exists() else '❌'} |
                | **CLAHE** | {'Enabled' if settings['use_clahe'] else 'Disabled'} |
                | **Grad-CAM** | {'Enabled' if settings['show_gradcam'] else 'Disabled'} |
                | **Server time** | {get_timestamp()} |
                """
            )

        else:

            ckpt = settings["checkpoint"]

            st.markdown(
                f"""
                | | |
                |---|---|
                | **Architecture** | `{settings['architecture']}` |
                | **Checkpoint** | `{ckpt}` |
                | **Checkpoint exists** | {'Yes' if ckpt is not None and ckpt.exists() else 'No'} |
                | **CLAHE** | {'Enabled' if settings['use_clahe'] else 'Disabled'} |
                | **Grad-CAM** | {'Enabled' if settings['show_gradcam'] else 'Disabled'} |
                | **Server time** | {get_timestamp()} |
                """
            )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**Training pipeline**")
    st.code(
        "python src/preprocess.py --input data/raw --output data/processed\n"
        "python src/train.py --data data/processed --arch resnet50 --epochs 30\n"
        "python src/evaluate.py --checkpoint models/best/oncolens_resnet50_best.pt",
        language="bash",
    )

    render_disclaimer()
