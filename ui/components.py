
"""Reusable Streamlit UI components for OncoLens AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

import config

from ui.services import AnalysisResult, default_checkpoint_path
from ui.state import clear_history, get_history, history_to_dataframe
from ui.styles import THEME, inject_styles
from utils import get_timestamp


CLINICAL_DISCLAIMER = (
    "Clinical Decision Support Tool ΓÇö Not a Diagnostic Device. "
    "This AI-generated output is intended to assist qualified healthcare "
    "professionals and must not replace expert medical judgment, "
    "comprehensive clinical evaluation, or established diagnostic protocols. "
    "All findings require verification by a licensed radiologist "
    "or appropriate specialist."
)


# =========================================================
# THEME AND HEADER
# =========================================================

def apply_theme() -> None:
    st.html(inject_styles())


def render_header() -> None:
    st.html(f"""
        <div class="ol-header">
            <h1>{config.PROJECT_NAME}</h1>
            <p>Breast Ultrasound Analysis ┬╖ AI-Assisted Clinical Decision Support</p>
            <span class="ol-badge">
                v{config.VERSION} ┬╖ Clinical Decision Support
            </span>
        </div>
    """)


def render_disclaimer() -> None:
    st.html(f"""
        <div class="ol-disclaimer">
            <strong>Medical Disclaimer:</strong>
            {CLINICAL_DISCLAIMER}
        </div>
    """)


# =========================================================
# SIDEBAR
# =========================================================

def render_sidebar_settings(
    project_root: Path,
) -> dict[str, Any]:

    st.sidebar.markdown(f"### {config.PROJECT_NAME}")

    page = st.sidebar.radio(
        "Navigation",
        [
            "Analysis Workstation",
            "Prediction History",
            "System Info",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("**MODEL ARCHITECTURE**")

    model_options = [
        "ensemble",
        *config.SUPPORTED_MODELS,
    ]

    architecture = st.sidebar.selectbox(
        "Architecture",
        model_options,
        index=0,
        format_func=lambda model: (
            "Ensemble (60/20/20)"
            if model == "ensemble"
            else model.replace("_", " ").title()
        ),
        label_visibility="collapsed",
        key="architecture_select",
    )

    ensemble_checkpoints = {
        model_name: (
            project_root
            / config.BEST_MODEL_DIR
            / f"oncolens_{model_name}_best.pt"
        )
        for model_name in (
            "resnet50",
            "densenet121",
            "efficientnet_b0",
        )
    }

    if architecture == "ensemble":
        checkpoint = ensemble_checkpoints["resnet50"]
    else:
        checkpoint = default_checkpoint_path(
            architecture,
            project_root,
        )

    st.sidebar.markdown("---")
    st.sidebar.markdown("**ANALYSIS OPTIONS**")

    use_clahe = st.sidebar.checkbox(
        "CLAHE preprocessing",
        value=True,
        key="use_clahe",
    )

    show_gradcam = st.sidebar.checkbox(
        "Generate Grad-CAM",
        value=True,
        key="show_gradcam",
    )

    auto_pdf = st.sidebar.checkbox(
        "Auto-generate PDF report",
        value=True,
        key="auto_pdf",
    )

    return {
        "page": page,
        "architecture": architecture,
        "checkpoint": checkpoint,
        "ensemble_checkpoints": ensemble_checkpoints,
        "use_clahe": use_clahe,
        "show_gradcam": show_gradcam,
        "auto_pdf": auto_pdf,
    }


# =========================================================
# PATIENT INFORMATION
# =========================================================

def render_patient_form() -> dict[str, Any]:

    with st.container(border=True):
        st.markdown("### Patient & Study Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            patient_id = st.text_input(
                "Patient ID *",
                placeholder="e.g. PT-2026-00142",
                help="Required for report generation and history tracking",
            )

            patient_name = st.text_input(
                "Patient name",
                placeholder="Optional",
            )

        with col2:
            age = st.number_input(
                "Age",
                min_value=0,
                max_value=120,
                value=0,
                step=1,
            )

            gender = st.selectbox(
                "Gender",
                ["Not specified", "Female", "Male"],
            )

        with col3:
            study_date = st.date_input("Study date")

        referring = st.text_input(
            "Referring physician",
            placeholder="Optional",
        )

        notes = st.text_area(
            "Clinical notes",
            placeholder=(
                "Presenting symptoms, prior imaging, relevant history..."
            ),
            height=80,
        )

    return {
        "patient_id": patient_id.strip(),
        "patient_name": patient_name.strip(),
        "age": age if age > 0 else None,
        "gender": gender,
        "body_site": "Breast",
        "study_date": study_date,
        "referring_physician": referring.strip(),
        "clinical_notes": notes.strip(),
    }


# =========================================================
# PROBABILITY BARS
# =========================================================

def render_probability_bars(
    prob_benign: float,
    prob_malignant: float,
) -> None:

    benign_pct = max(0.0, min(100.0, prob_benign * 100))
    malignant_pct = max(0.0, min(100.0, prob_malignant * 100))

    with st.container(border=True):
        st.markdown("### Class Probabilities")

        st.markdown(
            f"""
            <div class="ol-prob-row">
                <div class="ol-prob-label">
                    <span>Benign (Non-cancerous)</span>
                    <span>{benign_pct:.1f}%</span>
                </div>
                <div class="ol-prob-track">
                    <div class="ol-prob-fill-benign"
                         style="width:{benign_pct:.1f}%"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="ol-prob-row">
                <div class="ol-prob-label">
                    <span>Malignant (Cancerous)</span>
                    <span>{malignant_pct:.1f}%</span>
                </div>
                <div class="ol-prob-track">
                    <div class="ol-prob-fill-malignant"
                         style="width:{malignant_pct:.1f}%"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =========================================================
# PREDICTION CARD
# =========================================================

def render_prediction_card(
    result: AnalysisResult,
) -> None:

    is_malignant = result.is_malignant

    css_class = (
        "ol-prediction-malignant"
        if is_malignant
        else "ol-prediction-benign"
    )

    color = (
        THEME["malignant"]
        if is_malignant
        else THEME["benign"]
    )

    status = (
        "MALIGNANT SUSPICION"
        if is_malignant
        else "BENIGN APPEARANCE"
    )

    icon = "ΓÜá" if is_malignant else "Γ£ô"

    st.html(f"""
        <div class="{css_class}">
            <p class="ol-pred-label" style="color:{color}">
                {icon} {status}
            </p>
            <p class="ol-pred-conf" style="color:{color}">
                {result.confidence:.1%}
            </p>
            <p class="ol-pred-sub">
                AI Classification:
                <strong>{result.prediction_label}</strong> ┬╖
                Model: {result.architecture} ┬╖
                Device: {result.device}
            </p>
        </div>
    """)

    if result.is_borderline:
        st.warning(
            "Near decision boundary: the malignant probability "
            f"({result.prob_malignant:.1%}) is within "
            f"┬▒{result.borderline_margin:.0%} of the configured "
            f"{result.decision_threshold:.0%} cutoff. "
            "This warning is not a measure of clinical uncertainty."
        )


# =========================================================
# METRICS
# =========================================================

def render_metrics_row(
    result: AnalysisResult,
    patient: dict[str, Any],
) -> None:

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Benign probability",
            f"{result.prob_benign:.1%}",
        )

    with col2:
        st.metric(
            "Malignant probability",
            f"{result.prob_malignant:.1%}",
        )

    with col3:
        st.metric(
            "Patient ID",
            patient.get("patient_id") or "ΓÇö",
        )

    with col4:
        st.metric("Anatomical site", "Breast")


# =========================================================
# IMAGING AND GRAD-CAM
# =========================================================

def render_imaging_panel(
    raw_image: Any,
    result: AnalysisResult,
    show_gradcam: bool,
) -> None:

    with st.container(border=True):
        st.markdown("### Imaging Review")

        if show_gradcam and result.gradcam_overlay is not None:

            col1, col2, col3 = st.columns(3)

            with col1:
                st.image(
                    raw_image,
                    caption="Original ultrasound",
                    use_container_width=True,
                )

            with col2:
                st.image(
                    result.preprocessed_image,
                    caption="Preprocessed image",
                    use_container_width=True,
                )

            with col3:
                caption = (
                    "Grad-CAM ┬╖ ResNet50 component explanation"
                    if result.architecture.startswith("ensemble")
                    else "Grad-CAM ┬╖ Model attention map"
                )

                st.image(
                    result.gradcam_overlay,
                    caption=caption,
                    use_container_width=True,
                )

        else:
            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    raw_image,
                    caption="Original ultrasound",
                    use_container_width=True,
                )

            with col2:
                st.image(
                    result.preprocessed_image,
                    caption="Preprocessed image",
                    use_container_width=True,
                )


# =========================================================
# DOWNLOADS
# =========================================================

def render_downloads(
    result: AnalysisResult,
) -> None:

    with st.container(border=True):
        st.markdown("### Export & Downloads")

        cols = st.columns(4)

        if result.pdf_path and result.pdf_path.exists():
            with cols[0]:
                with open(result.pdf_path, "rb") as file:
                    st.download_button(
                        "PDF Report",
                        data=file.read(),
                        file_name=result.pdf_path.name,
                        mime="application/pdf",
                        use_container_width=True,
                    )

        if (
            result.processed_image_path
            and result.processed_image_path.exists()
        ):
            with cols[1]:
                with open(result.processed_image_path, "rb") as file:
                    st.download_button(
                        "Processed image",
                        data=file.read(),
                        file_name=result.processed_image_path.name,
                        mime="image/png",
                        use_container_width=True,
                    )

        if result.heatmap_path and result.heatmap_path.exists():
            with cols[2]:
                with open(result.heatmap_path, "rb") as file:
                    st.download_button(
                        "Grad-CAM image",
                        data=file.read(),
                        file_name=result.heatmap_path.name,
                        mime="image/png",
                        use_container_width=True,
                    )

        if result.raw_image_path and result.raw_image_path.exists():
            with cols[3]:
                with open(result.raw_image_path, "rb") as file:
                    st.download_button(
                        "Original image",
                        data=file.read(),
                        file_name=result.raw_image_path.name,
                        mime="image/png",
                        use_container_width=True,
                    )


# =========================================================
# CLINICAL RECOMMENDATION
# =========================================================

def render_clinical_recommendation(
    result: AnalysisResult,
) -> None:

    if result.is_malignant:
        st.warning(
            "The model indicates features associated with malignancy. "
            "Recommend specialist review and correlation with appropriate "
            "breast imaging criteria and institutional protocols."
        )
    else:
        st.success(
            "The model indicates features consistent with a benign "
            "appearance. Clinical correlation and appropriate follow-up "
            "remain essential."
        )


# =========================================================
# PREDICTION HISTORY
# =========================================================

def render_history_page(
    project_root: Path,
) -> None:

    st.subheader("Prediction History")

    st.caption(
        "Session-based log of analyses performed during this workstation session."
    )

    records = get_history()

    if not records:
        st.info(
            "No predictions recorded yet. Run an analysis from the Workstation tab."
        )
        return

    df = history_to_dataframe(records)

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        csv_bytes = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download history (CSV)",
            data=csv_bytes,
            file_name="oncolens_prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with col2:
        if st.button(
            "Clear session history",
            use_container_width=True,
        ):
            clear_history()
            st.rerun()

    with col3:
        st.metric("Total records", len(records))


# =========================================================
# SYSTEM INFORMATION
# =========================================================

def render_system_info_page(
    project_root: Path,
    settings: dict[str, Any],
) -> None:

    st.subheader("System Information")

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.markdown("### Application")

            st.markdown(
                f"""
                | Property | Value |
                |---|---|
                | Product | {config.PROJECT_NAME} |
                | Version | {config.VERSION} |
                | Author | {config.AUTHOR} |
                | Purpose | Breast ultrasound classification |
                | Classes | {', '.join(config.CLASS_NAMES)} |
                | Input size | {config.IMG_SIZE} ├ù {config.IMG_SIZE} px |
                """
            )

    with col2:
        with st.container(border=True):
            st.markdown("### Model Configuration")

            architecture = settings["architecture"]

            if architecture == "ensemble":
                model_description = (
                    "ResNet50 (60%) + DenseNet121 (20%) "
                    "+ EfficientNet-B0 (20%)"
                )

                checkpoints_exist = all(
                    path.exists()
                    for path in settings["ensemble_checkpoints"].values()
                )

            else:
                model_description = architecture.replace("_", " ").title()
                checkpoints_exist = settings["checkpoint"].exists()

            st.markdown(
                f"""
                | Property | Value |
                |---|---|
                | Architecture | {architecture} |
                | Models | {model_description} |
                | Checkpoints available | {'Yes' if checkpoints_exist else 'No'} |
                | CLAHE | {'Enabled' if settings['use_clahe'] else 'Disabled'} |
                | Grad-CAM | {'Enabled' if settings['show_gradcam'] else 'Disabled'} |
                | Server time | {get_timestamp()} |
                """
            )

    render_disclaimer()
