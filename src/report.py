"""
report.py

PDF Report Generator for OncoLens AI.

Author : Priyanka
Project : OncoLens AI
"""

from pathlib import Path

from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image
)

import config
from utils import get_timestamp


class ReportGenerator:
    """
    Generate professional PDF reports
    for medical image predictions.
    """

    def __init__(

        self,

        report_dir=config.REPORT_DIR

    ):

        self.report_dir = Path(report_dir)

        self.report_dir.mkdir(

            parents=True,

            exist_ok=True

        )

        self.styles = getSampleStyleSheet()

    # =====================================================
    # Generate PDF
    # =====================================================

    def generate(

        self,

        patient_id,

        prediction,

        confidence,

        image_path=None,

        heatmap_path=None,

        filename = None,
    ):
        patient_id = patient_id or "N/A"
        if filename is None:
            filename = (
                f"{patient_id}_"
                f"{get_timestamp().replace(':', '-').replace(' ', '_')}.pdf"
                )
        

        pdf_path = self.report_dir / filename

        document = SimpleDocTemplate(

            str(pdf_path)

        )

        story = []

        # ==================================================
        # Title
        # ==================================================

        story.append(

            Paragraph(

                f"<b>{config.PROJECT_NAME}</b>",

                self.styles["Title"]

            )

        )

        story.append(

            Paragraph(

                f"Version {config.VERSION}",

                self.styles["Heading2"]

            )

        )

        story.append(Spacer(1, 20))

        # ==================================================
        # Report Information
        # ==================================================

        story.append(

            Paragraph(

                "<b>Medical AI Diagnostic Report</b>",

                self.styles["Heading1"]

            )

        )

        story.append(Spacer(1, 15))

        story.append(

            Paragraph(

                f"<b>Generated:</b> {get_timestamp()}",

                self.styles["Normal"]

            )

        )

        story.append(

            Paragraph(

                f"<b>Patient ID:</b> {patient_id}",

                self.styles["Normal"]

            )

        )

        story.append(

            Paragraph(

                f"<b>Prediction:</b> {prediction}",

                self.styles["Normal"]

            )

        )

        story.append(

            Paragraph(

                f"<b>Confidence:</b> {confidence:.2%}",

                self.styles["Normal"]

            )

        )

        story.append(Spacer(1, 20))

        # ==================================================
        # Ultrasound Image
        # ==================================================

        if image_path:

            image_path = Path(image_path)

            if image_path.exists():

                story.append(

                    Paragraph(

                        "<b>Input Ultrasound Image</b>",

                        self.styles["Heading2"]

                    )

                )

                story.append(

                    Image(

                        str(image_path),

                        width=250,

                        height=250

                    )

                )

                story.append(Spacer(1, 20))

        # ==================================================
        # GradCAM
        # ==================================================

        if heatmap_path:

            heatmap_path = Path(heatmap_path)

            if heatmap_path.exists():

                story.append(

                    Paragraph(

                        "<b>Grad-CAM Visualization</b>",

                        self.styles["Heading2"]

                    )

                )

                story.append(

                    Image(

                        str(heatmap_path),

                        width=250,

                        height=250

                    )

                )

                story.append(Spacer(1, 20))

        # ==================================================
        # Recommendation
        # ==================================================

        story.append(

            Paragraph(

                "<b>Clinical Recommendation</b>",

                self.styles["Heading2"]

            )

        )

        recommendation = (

            "This AI-generated prediction should be "

            "reviewed by a qualified radiologist or "

            "medical specialist. Clinical diagnosis "

            "must always be based on complete patient "

            "history, physical examination, imaging "

            "findings, and additional laboratory tests "

            "where applicable."

        )

        story.append(

            Paragraph(

                recommendation,

                self.styles["Normal"]

            )

        )

        story.append(Spacer(1, 20))

        # ==================================================
        # Disclaimer
        # ==================================================

        story.append(

            Paragraph(

                "<b>Disclaimer</b>",

                self.styles["Heading2"]

            )

        )

        disclaimer = (

            "This report is generated by "

            f"{config.PROJECT_NAME} "

            "and is intended solely as a clinical "

            "decision-support tool for healthcare "

            "professionals. It is not intended to "

            "replace expert medical judgment or serve "

            "as a standalone diagnostic system."

        )

        story.append(

            Paragraph(

                disclaimer,

                self.styles["Normal"]

            )

        )

        # ==================================================
        # Build PDF
        # ==================================================

        document.build(story)

        print(

            f"\nPDF Report Saved:\n{pdf_path}"

        )

        return pdf_path