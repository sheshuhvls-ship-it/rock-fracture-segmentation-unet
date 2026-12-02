"""Generate a downloadable PDF summary for a single image analysis."""

from __future__ import annotations

from io import BytesIO
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _image_buffer(image: np.ndarray) -> BytesIO:
    buffer = BytesIO()
    PILImage.fromarray(np.asarray(image, dtype=np.uint8)).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def create_analysis_pdf(
    original_rgb: np.ndarray,
    segmented_mask: np.ndarray,
    overlay_rgb: np.ndarray,
    filename: str,
    measurements: dict[str, Any],
    severity: str,
    confidence_percent: float,
    model_name: str,
) -> bytes:
    """Create a self-contained PDF report with measurements and comparison images."""
    pdf_buffer = BytesIO()
    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=letter,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CenteredTitle", parent=styles["Title"], alignment=TA_CENTER))
    story: list[Any] = [
        Paragraph("Rock Fracture Segmentation Analysis", styles["CenteredTitle"]),
        Spacer(1, 8),
        Paragraph(f"<b>Image:</b> {escape(filename)}", styles["BodyText"]),
        Paragraph(f"<b>Model:</b> {model_name}", styles["BodyText"]),
        Paragraph(
            "<b>Mean pixel confidence:</b> "
            f"{confidence_percent:.2f}% (mean maximum per-pixel probability; not calibrated)",
            styles["BodyText"],
        ),
        Paragraph(f"<b>Screening severity:</b> {severity}", styles["BodyText"]),
        Spacer(1, 12),
    ]

    original_flowable = Image(_image_buffer(original_rgb), width=2.15 * inch, height=2.15 * inch, kind="proportional")
    mask_flowable = Image(
        _image_buffer(np.asarray(segmented_mask, dtype=np.uint8) * 255),
        width=2.15 * inch,
        height=2.15 * inch,
        kind="proportional",
    )
    overlay_flowable = Image(_image_buffer(overlay_rgb), width=2.15 * inch, height=2.15 * inch, kind="proportional")
    comparison = Table(
        [[
            Paragraph("Original image", styles["Heading3"]),
            Paragraph("Binary segmentation mask", styles["Heading3"]),
            Paragraph("Fracture overlay", styles["Heading3"]),
        ], [original_flowable, mask_flowable, overlay_flowable]],
        colWidths=[2.3 * inch, 2.3 * inch, 2.3 * inch],
    )
    comparison.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.lightgrey),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([comparison, Spacer(1, 14)])

    rows = [
        ["Measurement", "Result"],
        ["Fracture area", f"{measurements['area_px']:,} px"],
        ["Fractured image area", f"{measurements['area_percent']:.4f}%"],
        ["Approximate skeleton length", f"{measurements['length_px_approx']:,} px"],
        ["Mean estimated width", f"{measurements['mean_width_px']:.2f} px"],
        ["Maximum estimated width", f"{measurements['max_width_px']:.2f} px"],
        ["Connected fracture regions", str(measurements["component_count"])],
    ]
    if measurements["pixels_per_mm"] is not None:
        rows.extend(
            [
                ["Calibration", f"{measurements['pixels_per_mm']:.4g} px/mm"],
                ["Approximate length", f"{measurements['length_mm_approx']:.3f} mm"],
                ["Mean estimated width", f"{measurements['mean_width_mm']:.3f} mm"],
                ["Maximum estimated width", f"{measurements['max_width_mm']:.3f} mm"],
                ["Approximate area", f"{measurements['area_mm2']:.3f} mm²"],
            ]
        )
    table = Table(rows, colWidths=[3.3 * inch, 3.7 * inch], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#24415f")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.lightgrey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6f9")]),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend(
        [
            Paragraph("Measurements", styles["Heading2"]),
            table,
            Spacer(1, 12),
            Paragraph(
                "<b>Interpretation limits:</b> Length, width, and area are image-space estimates. "
                "Physical units are estimates based on the user-supplied pixel calibration. "
                "Severity is a configurable image-screening heuristic, not a validated "
                "geotechnical or structural safety classification. Model confidence is not "
                "probability calibration. Results require expert review.",
                styles["BodyText"],
            ),
        ]
    )
    document.build(story)
    return pdf_buffer.getvalue()
