"""Generates a structured, human-verifiable PDF report from a DocumentResult with proper text wrapping."""

from __future__ import annotations

import io
from typing import List
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Flowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from medocr.schemas import DocumentResult, EvaluationReport


def render_result_pdf(
    result: DocumentResult,
    evaluation: EvaluationReport | None = None,
) -> bytes:
    """Render a clean medical-extraction verification PDF in memory (zero cell overflow)."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"MedOCR Extraction Report - {result.document_id}",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "MedTitle",
        parent=styles["Heading1"],
        fontSize=15,
        textColor=colors.HexColor("#0F3D5E"),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "MedH2",
        parent=styles["Heading2"],
        fontSize=11.5,
        textColor=colors.HexColor("#0F3D5E"),
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "MedBody",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=13.5,
    )
    cell_style = ParagraphStyle(
        "MedCell",
        parent=styles["BodyText"],
        fontSize=8.5,
        leading=11.5,
        wordWrap="LTR",
        splitLongWords=True,
    )
    cell_bold_style = ParagraphStyle(
        "MedCellBold",
        parent=cell_style,
        fontName="Helvetica-Bold",
    )
    cell_hdr_style = ParagraphStyle(
        "MedCellHdr",
        parent=cell_bold_style,
        textColor=colors.white,
    )
    mono_style = ParagraphStyle(
        "MedMono",
        parent=styles["Code"],
        fontName="Courier",
        fontSize=8.5,
        leading=12,
        backColor=colors.HexColor("#F8FAFC"),
        borderPadding=6,
        wordWrap="LTR",
    )
    notice_style = ParagraphStyle(
        "MedNotice",
        parent=styles["BodyText"],
        fontSize=8.5,
        textColor=colors.HexColor("#7C2D12"),
        backColor=colors.HexColor("#FEF3C7"),
        borderPadding=6,
        spaceAfter=8,
    )

    def _p(text: str, style: ParagraphStyle = cell_style) -> Paragraph:
        return Paragraph(escape(str(text)), style)

    story: List[Flowable] = [
        Paragraph("MedOCR — Extraction & Verification Report", title_style),
        Paragraph(escape(result.processing_metadata.assistive_notice), notice_style),
    ]

    status_label = "HUMAN REVIEW REQUIRED" if result.needs_human_review else "PASSED QUALITY GATE"
    meta_rows = [
        [_p("Document ID", cell_bold_style), _p(result.document_id), _p("Schema Version", cell_bold_style), _p(result.schema_version)],
        [_p("Source File", cell_bold_style), _p(result.filename), _p("Source Type", cell_bold_style), _p(result.source_type.value)],
        [_p("Engine Used", cell_bold_style), _p(f"{result.engine_used} ({result.engine_version})"), _p("Pages", cell_bold_style), _p(str(result.processing_metadata.page_count))],
        [_p("Mean Word Confidence", cell_bold_style), _p(f"{result.mean_word_confidence:.2%}"), _p("Content Coverage", cell_bold_style), _p(f"{result.content_coverage:.1%}")],
        [_p("Unread Ink Regions", cell_bold_style), _p(str(result.unread_regions_total)), _p("Review Status", cell_bold_style), _p(status_label)],
        [
            _p("Flagged Tokens", cell_bold_style),
            _p(f"{result.flagged_tokens_total} total ({result.critical_tokens_flagged}/{result.critical_tokens_total} critical)"),
            _p("Duration", cell_bold_style),
            _p(f"{result.processing_metadata.duration_ms:.1f} ms"),
        ],
    ]
    meta_table = Table(meta_rows, colWidths=[34 * mm, 64 * mm, 32 * mm, 48 * mm])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EFF6FF")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#EFF6FF")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 6))

    if evaluation is not None:
        story.append(Paragraph("Ground-Truth Accuracy Evaluation", h2_style))
        eval_rows = [
            [_p("Metric", cell_hdr_style), _p("Value", cell_hdr_style), _p("Target", cell_hdr_style)],
            [_p("Character Error Rate (CER)"), _p(f"{evaluation.cer:.2%}"), _p("<= 5.00%")],
            [_p("Word Error Rate (WER)"), _p(f"{evaluation.wer:.2%}"), _p("<= 5.00%")],
            [
                _p("Critical-Token Recall / Precision"),
                _p(f"{evaluation.critical_token_recall:.2%} / {evaluation.critical_token_precision:.2%} ({evaluation.critical_tokens_matched}/{evaluation.critical_tokens_total})"),
                _p(">= 95.00%"),
            ],
            [
                _p("Row Recall"),
                _p(f"{evaluation.row_recall:.2%} ({evaluation.rows_recovered}/{evaluation.rows_expected})"),
                _p(">= 95.00%"),
            ],
            [_p("Silent Omissions"), _p(str(evaluation.silent_omissions)), _p("0")],
            [_p("Gate Result", cell_bold_style), _p("PASS" if evaluation.passes_95_gate else "FAIL", cell_bold_style), _p("PASS")],
        ]
        ev_table = Table(eval_rows, colWidths=[60 * mm, 82 * mm, 36 * mm])
        ev_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F3D5E")),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(ev_table)
        story.append(Spacer(1, 6))

    all_visuals = [va for p in result.pages for va in p.visual_assets]
    if all_visuals:
        story.append(Paragraph("Embedded Visual Assets (Charts, Graphs & Medical Scans)", h2_style))
        va_rows = [
            [
                _p("Asset", cell_hdr_style),
                _p("Type / Modality", cell_hdr_style),
                _p("Caption & Extracted Labels / Markers", cell_hdr_style),
                _p("Review", cell_hdr_style),
            ]
        ]
        for va in all_visuals:
            detail_lines = []
            if va.caption:
                detail_lines.append(f"<b>Caption:</b> {escape(va.caption)}")
            if va.chart_data_points:
                detail_lines.append(
                    f"<b>Data Points:</b> {escape(', '.join(va.chart_data_points[:10]))}"
                )
            if va.burned_in_markers:
                detail_lines.append(
                    f"<b>Scan Markers:</b> {escape(', '.join(va.burned_in_markers[:10]))}"
                )
            if va.extracted_text and not va.burned_in_markers:
                snippet = va.extracted_text[:160] + ("..." if len(va.extracted_text) > 160 else "")
                detail_lines.append(f"<b>OCR Text:</b> {escape(snippet)}")
            if va.safety_notice:
                detail_lines.append(f"<i>{escape(va.safety_notice)}</i>")

            detail_para = Paragraph("<br/>".join(detail_lines) or "Visual asset extracted", cell_style)
            va_rows.append(
                [
                    _p(f"{va.asset_id}\n(Page {va.page_number})"),
                    _p(f"{va.asset_type.value}\n({va.modality_hint})"),
                    detail_para,
                    _p("CLINICIAN" if va.requires_clinician_visual_review else "OK", cell_bold_style),
                ]
            )
        va_tbl = Table(va_rows, colWidths=[24 * mm, 34 * mm, 96 * mm, 24 * mm], repeatRows=1)
        va_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F4C5C")),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(va_tbl)
        story.append(Spacer(1, 6))

    if result.review_reasons:
        story.append(Paragraph("Review Flags", h2_style))
        for reason in result.review_reasons:
            story.append(Paragraph(f"• {escape(reason)}", body_style))

    for page in result.pages:
        story.append(
            Paragraph(
                f"Page {page.page_number} — Mean Word Conf: {page.mean_word_confidence:.2%} | "
                f"Coverage: {page.content_coverage:.1%}"
                + (" [REVIEW]" if page.needs_human_review else ""),
                h2_style,
            )
        )
        escaped_text = escape(page.text or "(No text extracted)").replace("\n", "<br/>")
        story.append(Paragraph(escaped_text, mono_style))

        flagged = [t for t in page.tokens if t.needs_human_review]
        if flagged:
            story.append(Spacer(1, 4))
            story.append(
                Paragraph(
                    "Flagged tokens for human verification: "
                    + ", ".join(f"{escape(t.text)} ({t.confidence:.2%})" for t in flagged[:30]),
                    body_style,
                )
            )

    doc.build(story)
    return buf.getvalue()
