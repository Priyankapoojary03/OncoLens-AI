
"""
OncoLens AI — Clinical Decision Support System

Professional Streamlit dashboard for ultrasound cyst malignancy classification.

Run from the oncolens-ai/ directory:
    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

# ---------------------------------------------------------------------------
# Path setup — backend modules live in src/
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from utils import create_directories  # noqa: E402

from ui.components import (  # noqa: E402
    apply_theme,
    render_clinical_recommendation,
    render_disclaimer,
    render_downloads,
    render_header,
    render_history_page,
    render_imaging_panel,
    render_metrics_row,
    render_patient_form,
    render_prediction_card,
    render_probability_bars,
    render_sidebar_settings,
    render_system_info_page,
)

from ui.services import (  # noqa: E402
    AnalysisResult,
    generate_pdf_report,
    run_analysis,
)

from ui.state import add_to_history, init_session_state  # noqa: E402


def render_analysis_workstation(settings: dict) -> None:
    """Main analysis workflow: patient form → upload → predict → report."""

    patient = render_patient_form()

    st.markdown(
        '<div class="ol-card">'
        '<div class="ol-card-title">Ultrasound Image Upload</div>',
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Select ultrasound study image",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        help="Upload a single ultrasound image of the cyst or lesion under review.",
        label_visibility="collapsed",
    )

    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded is None:
        st.info(
            "Upload an ultrasound image and enter a Patient ID to begin analysis. "
            "Supported formats: PNG, JPG, JPEG, BMP, TIFF."
        )
        _render_workstation_guide()
        return

    raw_image = Image.open(uploaded).convert("RGB")

    preview_col, action_col = st.columns([3, 1])

    with preview_col:
        st.image(
            raw_image,
            caption=f"Study image · {uploaded.name}",
            width="stretch",
        )

    with action_col:
        st.markdown("**Analysis controls**")

        if not patient["patient_id"]:
            st.warning("Patient ID is required before running analysis.")

        analyze = st.button(
            "Run AI Analysis",
            type="primary",
            width="stretch",
            disabled=not patient["patient_id"],
        )

        st.caption(
            "Pipeline: preprocessing → 3-model ensemble → Grad-CAM → PDF report"
        )

    if not analyze:
        return

    try:
        with st.spinner("Running AI analysis pipeline…"):

            result: AnalysisResult = run_analysis(
                raw_image=raw_image,
                checkpoint=settings["checkpoint"],
                architecture=settings["architecture"],
                use_clahe=settings["use_clahe"],
                generate_gradcam=settings["show_gradcam"],
                project_root=PROJECT_ROOT,
                patient_id=patient["patient_id"],
            )

            if settings["auto_pdf"]:
                generate_pdf_report(
                    result,
                    patient["patient_id"],
                    PROJECT_ROOT,
                )

        st.success(
            f"Analysis completed successfully.\n\n"
            f"Prediction: {result.prediction_label}\n"
            f"Confidence: {result.confidence:.1%}"
        )

        left, right = st.columns([1, 1])

        with left:
            render_prediction_card(result)
            render_probability_bars(
                result.prob_benign,
                result.prob_malignant,
            )

        with right:
            render_metrics_row(result, patient)
            render_clinical_recommendation(result)

        render_imaging_panel(
            raw_image,
            result,
            settings["show_gradcam"],
        )

        render_downloads(result)

        add_to_history(
            {
                "patient_id": patient["patient_id"],
                "patient_name": patient["patient_name"],
                "prediction": result.prediction_label,
                "confidence": f"{result.confidence:.1%}",
                "prob_benign": f"{result.prob_benign:.1%}",
                "prob_malignant": f"{result.prob_malignant:.1%}",
                "body_site": patient["body_site"],
                "architecture": result.architecture,
                "filename": uploaded.name,
                "pdf_path": (
                    str(result.pdf_path) if result.pdf_path else ""
                ),
            }
        )

        st.session_state["current_result"] = result

    except FileNotFoundError as exc:
        st.error(str(exc))

    except Exception as exc:
        st.error(f"Analysis failed: {exc}")

        with st.expander("Technical details"):
            st.exception(exc)


def _render_workstation_guide() -> None:
    """Quick-start guide shown before first upload."""

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            '<div class="ol-card">'
            '<div class="ol-card-title">Workflow</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            "1. Enter **Patient ID** and study metadata\n"
            "2. Upload the **ultrasound image**\n"
            "3. Click **Run AI Analysis**\n"
            "4. Review prediction, Grad-CAM, and clinical recommendation\n"
            "5. Download the **PDF report** for the medical record"
        )

        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown(
            '<div class="ol-card">'
            '<div class="ol-card-title">Model training</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            "A trained checkpoint is required. Place weights at:\n\n"
            "`models/best/oncolens_resnet50_best.pt`\n\n"
            "Train with the BUSI dataset via `src/preprocess.py` "
            "and `src/train.py`."
        )

        st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    """Application entry point."""

    st.set_page_config(
        page_title="OncoLens AI — Clinical Decision Support",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    create_directories()
    init_session_state()
    apply_theme()

    render_header()

    st.markdown("")
    render_disclaimer()
    st.markdown("")

    settings = render_sidebar_settings(PROJECT_ROOT)

    page = settings["page"]

    if page == "Prediction History":
        render_history_page(PROJECT_ROOT)

    elif page == "System Info":
        render_system_info_page(PROJECT_ROOT, settings)

    else:
        render_analysis_workstation(settings)

    st.markdown("---")

    st.caption(
        "OncoLens AI v1.0 | Research Use Only | "
        "Not intended for clinical diagnosis."
    )


if __name__ == "__main__":
    main()
