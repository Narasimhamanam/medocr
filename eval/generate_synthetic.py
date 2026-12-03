"""Generate Phase 1 synthetic digital medical documents with exact ground truth."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import docx
from docx.shared import Inches
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cv2
from reportlab.platypus import Image as RLImage
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from medocr.eval_metrics import extract_critical_tokens


def _find_clean_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _save_gt(out_dir: Path, stem: str, filename: str, gt_text: str, expected_engine: str) -> Dict:
    gt_path = out_dir / f"{stem}.gt.txt"
    gt_path.write_text(gt_text, encoding="utf-8")
    crit = extract_critical_tokens(gt_text)
    return {
        "id": stem,
        "file": filename,
        "ground_truth_file": gt_path.name,
        "expected_engine": expected_engine,
        "critical_tokens_expected": [{"token": t, "category": c} for t, c in crit],
    }


def _gen_pdf_prescription(out_dir: Path) -> Dict:
    stem = "pdf_01_prescription"
    pdf_path = out_dir / f"{stem}.pdf"
    lines = [
        "APOLLO DIGITAL CLINIC - OUTPATIENT PRESCRIPTION",
        "Patient ID: UHID-AP-2026-00412 | Date: 2026-11-18",
        "Patient: Ramesh Kumar (Age 54, Male) | Weight: 72.5 kg | BP: 138/86 mmHg",
        "Diagnosis: Type 2 Diabetes Mellitus, Essential Hypertension",
        "Rx Medications:",
        "1. Metformin 500 mg - 1 tablet twice daily after meals for 30 days",
        "2. Amlodipine 5 mg - 1 tablet once daily in the morning",
        "3. Atorvastatin 20 mg - 1 tablet at bedtime",
        "4. Levothyroxine 50 mcg - 1 tablet empty stomach before breakfast",
        "Follow-up: Review HbA1c (target < 7.0%) on 2026-12-18.",
        "Dr. S. Lakshmi Narayana, MD | Reg No: APMC-44912",
    ]
    c = rl_canvas.Canvas(str(pdf_path), pagesize=A4)
    w, h = A4
    y = h - 55
    for idx, line in enumerate(lines):
        if idx == 0:
            c.setFont("Helvetica-Bold", 14)
        elif idx in (4, 10):
            c.setFont("Helvetica-Bold", 11)
        else:
            c.setFont("Helvetica", 10.5)
        c.drawString(45, y, line)
        y -= 24
    c.save()
    return _save_gt(out_dir, stem, pdf_path.name, "\n".join(lines), "native_pdf")


def _gen_pdf_lab_report(out_dir: Path) -> Dict:
    stem = "pdf_02_lab_report"
    pdf_path = out_dir / f"{stem}.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm)
    styles = getSampleStyleSheet()
    header_lines = [
        "VIJAYA DIAGNOSTIC CENTRE - BIOCHEMISTRY & HEMATOLOGY REPORT",
        "Patient Name: Kiran Rao | Lab Accession: LAB-994102 | Patient ID: MRN-849201 | Collected: 2026-11-20",
    ]
    rows = [
        ["Test Name", "Result", "Unit", "Reference Range"],
        ["Hemoglobin", "13.4", "g/dL", "13.0-17.0 g/dL"],
        ["Fasting Blood Glucose", "118", "mg/dL", "70-100 mg/dL"],
        ["HbA1c", "6.8", "%", "4.0-5.6 %"],
        ["Serum Creatinine", "0.95", "mg/dL", "0.7-1.3 mg/dL"],
        ["TSH", "2.45", "mIU/L", "0.4-4.0 mIU/L"],
        ["Total Cholesterol", "192", "mg/dL", "< 200 mg/dL"],
    ]
    story = [
        Paragraph(header_lines[0], styles["Heading2"]),
        Paragraph(header_lines[1], styles["Normal"]),
        Spacer(1, 10),
    ]
    tbl = Table(rows, colWidths=[55 * mm, 28 * mm, 28 * mm, 55 * mm])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(tbl)
    footer = "Verified electronically on 2026-11-20. Interpret values alongside clinical history."
    story.append(Spacer(1, 12))
    story.append(Paragraph(footer, styles["Normal"]))
    doc.build(story)

    gt_lines = header_lines + [" ".join(r) for r in rows] + [footer]
    return _save_gt(out_dir, stem, pdf_path.name, "\n".join(gt_lines), "native_pdf")


def _gen_pdf_discharge_2page(out_dir: Path) -> Dict:
    stem = "pdf_03_discharge_2page"
    pdf_path = out_dir / f"{stem}.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4)
    styles = getSampleStyleSheet()
    p1 = [
        "DISCHARGE SUMMARY - GENERAL MEDICINE WARD",
        "Patient ID: PID-2026-7781 | Admission Date: 2026-11-10 | Discharge Date: 2026-11-14",
        "Vitals at Discharge: Temp 36.8 °C, Pulse 76 bpm, BP 124/78 mmHg, SpO2 99%",
        "Hospital Course: Patient presented with community-acquired pneumonia and responded well to intravenous Ceftriaxone 1 g once daily and oral Azithromycin 500 mg.",
    ]
    p2 = [
        "DISCHARGE MEDICATIONS AND FOLLOW-UP",
        "1. Amoxicillin 500 mg three times daily for 5 days",
        "2. Paracetamol 650 mg every 6 hours if fever exceeds 38.0 °C",
        "3. Pantoprazole 40 mg once daily before breakfast for 7 days",
        "Follow-up Clinic Visit: 2026-11-24 with repeat CBC and Chest X-ray.",
    ]
    story = [Paragraph(t, styles["Normal"]) for t in p1]
    story.append(PageBreak())
    story.extend(Paragraph(t, styles["Normal"]) for t in p2)
    doc.build(story)
    return _save_gt(out_dir, stem, pdf_path.name, "\n".join(p1 + p2), "native_pdf")


def _gen_pdf_multicolumn(out_dir: Path) -> Dict:
    stem = "pdf_04_consult_note"
    pdf_path = out_dir / f"{stem}.pdf"
    lines = [
        "CARDIOLOGY CONSULTATION NOTE",
        "Patient ID: MRN-551029 | Consult Date: 2026-11-22",
        "Chief Complaint: Mild exertional dyspnea for 2 weeks.",
        "Current Meds: Lisinopril 10 mg daily, Aspirin 75 mg daily, Clopidogrel 75 mg daily.",
        "Echocardiogram: LVEF 58% (normal >= 55%), no regional wall motion abnormality.",
        "Plan: Continue Lisinopril 10 mg, add Metoprolol 25 mg once daily, review on 2026-12-22.",
    ]
    c = rl_canvas.Canvas(str(pdf_path), pagesize=A4)
    w, h = A4
    c.setFont("Times-Bold", 13)
    c.drawString(50, h - 60, lines[0])
    c.setFont("Courier", 10)
    c.drawString(50, h - 85, lines[1])
    y = h - 120
    c.setFont("Times-Roman", 11)
    for line in lines[2:]:
        c.drawString(50, y, line)
        y -= 26
    c.save()
    return _save_gt(out_dir, stem, pdf_path.name, "\n".join(lines), "native_pdf")


def _gen_docx_prescription(out_dir: Path) -> Dict:
    stem = "docx_01_prescription"
    path = out_dir / f"{stem}.docx"
    d = docx.Document()
    d.sections[0].header.paragraphs[0].text = "CARE MEDICAL CENTER - DIGITAL PRESCRIPTION"
    d.add_paragraph("Patient ID: UHID-2026-88310 | Date: 2026-11-19")
    d.add_paragraph("Diagnosis: Acute Bacterial Sinusitis")
    tbl = d.add_table(rows=3, cols=4)
    data = [
        ["Medication", "Strength", "Frequency", "Duration"],
        ["Amoxicillin", "500 mg", "TID", "7 days"],
        ["Paracetamol", "500 mg", "PRN fever", "5 days"],
    ]
    for r_i, row in enumerate(data):
        for c_i, val in enumerate(row):
            tbl.cell(r_i, c_i).text = val
    d.add_paragraph("Follow-up Date: 2026-11-26 if symptoms persist.")
    d.sections[0].footer.paragraphs[0].text = "Confidential Medical Record - Verify Before Dispensing"
    d.save(str(path))

    gt_lines = [
        "CARE MEDICAL CENTER - DIGITAL PRESCRIPTION",
        "Patient ID: UHID-2026-88310 | Date: 2026-11-19",
        "Diagnosis: Acute Bacterial Sinusitis",
        "Medication | Strength | Frequency | Duration",
        "Amoxicillin | 500 mg | TID | 7 days",
        "Paracetamol | 500 mg | PRN fever | 5 days",
        "Follow-up Date: 2026-11-26 if symptoms persist.",
        "Confidential Medical Record - Verify Before Dispensing",
    ]
    return _save_gt(out_dir, stem, path.name, "\n".join(gt_lines), "native_docx")


def _gen_docx_lab_report(out_dir: Path) -> Dict:
    stem = "docx_02_lab_report"
    path = out_dir / f"{stem}.docx"
    d = docx.Document()
    d.add_paragraph("METROPOLIS LABS - RENAL & ELECTROLYTE PANEL")
    d.add_paragraph("Patient ID: MRN-330419 | Report Date: 2026-11-21")
    tbl = d.add_table(rows=5, cols=4)
    data = [
        ["Parameter", "Observed", "Unit", "Reference Range"],
        ["Sodium", "139", "mEq/L", "136-145 mEq/L"],
        ["Potassium", "4.2", "mEq/L", "3.5-5.1 mEq/L"],
        ["Blood Urea", "28", "mg/dL", "15-40 mg/dL"],
        ["Serum Creatinine", "1.05", "mg/dL", "0.7-1.3 mg/dL"],
    ]
    for r_i, row in enumerate(data):
        for c_i, val in enumerate(row):
            tbl.cell(r_i, c_i).text = val
    d.save(str(path))

    gt_lines = [
        "METROPOLIS LABS - RENAL & ELECTROLYTE PANEL",
        "Patient ID: MRN-330419 | Report Date: 2026-11-21",
    ] + [" | ".join(r) for r in data]
    return _save_gt(out_dir, stem, path.name, "\n".join(gt_lines), "native_docx")


def _gen_docx_discharge(out_dir: Path) -> Dict:
    stem = "docx_03_discharge"
    path = out_dir / f"{stem}.docx"
    d = docx.Document()
    d.add_paragraph("ENDOCRINOLOGY DISCHARGE NOTE")
    d.add_paragraph("Patient ID: PID-2026-5012 | Date: 2026-11-25")
    d.add_paragraph("Regimen: Insulin Glargine 14 IU subcutaneous at bedtime and Metformin 500 mg twice daily.")
    d.add_paragraph("Target fasting glucose: 80-130 mg/dL. Monitor hypoglycemia (< 70 mg/dL).")
    d.save(str(path))

    gt_lines = [
        "ENDOCRINOLOGY DISCHARGE NOTE",
        "Patient ID: PID-2026-5012 | Date: 2026-11-25",
        "Regimen: Insulin Glargine 14 IU subcutaneous at bedtime and Metformin 500 mg twice daily.",
        "Target fasting glucose: 80-130 mg/dL. Monitor hypoglycemia (< 70 mg/dL).",
    ]
    return _save_gt(out_dir, stem, path.name, "\n".join(gt_lines), "native_docx")


def _render_clean_image(
    path: Path,
    lines: List[str],
    *,
    width: int = 1650,
    font_size: int = 34,
    line_gap: int = 22,
    fmt: str = "PNG",
) -> None:
    font_title = _find_clean_font(font_size + 6, bold=True)
    font_body = _find_clean_font(font_size, bold=False)
    margin = 70
    height = margin * 2 + len(lines) * (font_size + line_gap) + 40
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    y = margin
    for idx, line in enumerate(lines):
        f = font_title if idx == 0 else font_body
        draw.text((margin, y), line, fill=(15, 23, 42), font=f)
        y += font_size + line_gap
    if fmt == "JPEG":
        img.save(str(path), format="JPEG", quality=96, subsampling=0)
    else:
        img.save(str(path), format="PNG")


def _gen_image_cases(out_dir: Path) -> List[Dict]:
    cases: List[Dict] = []

    # 1. Clean PNG Prescription
    s1 = "img_01_prescription_png"
    l1 = [
        "SUNRISE HEALTH CLINIC - DIGITAL PRESCRIPTION",
        "Patient ID: UHID-2026-10492 | Date: 2026-11-22",
        "BP: 130/82 mmHg | Heart Rate: 74 bpm | Temp: 98.4 °F",
        "1. Losartan 50 mg - Once daily in the morning",
        "2. Aspirin 75 mg - Once daily after lunch",
        "3. Rosuvastatin 10 mg - Once daily at night",
        "Review Date: 2026-12-22 with Lipid Profile",
    ]
    p1 = out_dir / f"{s1}.png"
    _render_clean_image(p1, l1, fmt="PNG")
    cases.append(_save_gt(out_dir, s1, p1.name, "\n".join(l1), "tesseract_ocr"))

    # 2. Clean PNG Lab Table
    s2 = "img_02_lab_panel_png"
    l2 = [
        "DIAGNOSTIC LAB REPORT - LIPID PROFILE",
        "Patient ID: MRN-774012 | Collected: 2026-11-23",
        "Total Cholesterol: 185 mg/dL (Reference: < 200 mg/dL)",
        "LDL Cholesterol: 98 mg/dL (Reference: < 100 mg/dL)",
        "HDL Cholesterol: 52 mg/dL (Reference: >= 40 mg/dL)",
        "Triglycerides: 142 mg/dL (Reference: < 150 mg/dL)",
        "Fasting Glucose: 94 mg/dL (Reference: 70-100 mg/dL)",
    ]
    p2 = out_dir / f"{s2}.png"
    _render_clean_image(p2, l2, fmt="PNG")
    cases.append(_save_gt(out_dir, s2, p2.name, "\n".join(l2), "tesseract_ocr"))

    # 3. Clean High-Quality JPG Clinical Summary
    s3 = "img_03_clinical_summary_jpg"
    l3 = [
        "OUTPATIENT CLINICAL SUMMARY",
        "Patient ID: PID-991820 | Visit Date: 2026-11-24",
        "Diagnosis: Hypothyroidism and Mild Iron Deficiency Anemia",
        "Levothyroxine 75 mcg once daily before breakfast",
        "Hemoglobin: 11.2 g/dL (Reference: 12.0-15.5 g/dL)",
        "TSH: 5.8 mIU/L (Reference: 0.4-4.0 mIU/L)",
        "Next Review: 2027-01-15 with repeat TSH and CBC",
    ]
    p3 = out_dir / f"{s3}.jpg"
    _render_clean_image(p3, l3, fmt="JPEG")
    cases.append(_save_gt(out_dir, s3, p3.name, "\n".join(l3), "tesseract_ocr"))

    # 4. Clean PNG Dosage Precision Card (5 mg vs 50 mg, decimals)
    s4 = "img_04_dosage_card_png"
    l4 = [
        "HIGH-ALERT MEDICATION SCHEDULE",
        "Patient ID: MRN-602115 | Updated: 2026-11-26",
        "Warfarin 2.5 mg once daily at 18:00 (Target INR 2.0-3.0)",
        "Amlodipine 5 mg morning vs Metoprolol 50 mg evening",
        "Furosemide 20 mg once daily in the morning",
        "Glimepiride 1.5 mg before breakfast",
    ]
    p4 = out_dir / f"{s4}.png"
    _render_clean_image(p4, l4, fmt="PNG")
    cases.append(_save_gt(out_dir, s4, p4.name, "\n".join(l4), "tesseract_ocr"))

    # 5. Image-only PDF (no embedded text layer -> verifies PDF router fallback to OCR!)
    s5 = "imgpdf_05_raster_rx"
    p5_pdf = out_dir / f"{s5}.pdf"
    with Image.open(p1) as im:
        im.save(str(p5_pdf), "PDF", resolution=200.0)
    cases.append(_save_gt(out_dir, s5, p5_pdf.name, "\n".join(l1), "tesseract_ocr"))

    return cases




def _make_hba1c_chart_png(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.2), dpi=200)
    dates = ["2026-03", "2026-06", "2026-09", "2026-12"]
    vals = [7.8, 7.4, 7.1, 6.5]
    ax.plot(dates, vals, marker="o", linewidth=2.5, color="#0F4C5C", label="HbA1c (%)")
    ax.axhline(7.0, linestyle="--", color="#DC2626", linewidth=1.4, label="Target < 7.0%")
    for x, y in zip(dates, vals):
        ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=10, fontweight="bold")
    ax.set_title("HbA1c Longitudinal Trend (%)", fontsize=12, fontweight="bold")
    ax.set_ylabel("HbA1c (%)")
    ax.set_ylim(5.5, 8.8)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(str(path), dpi=200, facecolor="white")
    plt.close(fig)


def _make_lipid_bar_chart_png(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 3.0), dpi=200)
    labels = ["Total Chol", "LDL", "HDL", "Triglycerides"]
    vals = [185, 98, 52, 142]
    bars = ax.bar(labels, vals, color=["#0F4C5C", "#0D9488", "#16A34A", "#D97706"], width=0.55)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 5, f"{v} mg/dL", ha="center", fontsize=9.5, fontweight="bold")
    ax.set_title("Lipid Profile Bar Chart (mg/dL)", fontsize=12, fontweight="bold")
    ax.set_ylabel("mg/dL")
    ax.set_ylim(0, 230)
    fig.tight_layout()
    fig.savefig(str(path), dpi=200, facecolor="white")
    plt.close(fig)


def _make_synthetic_scan_png(path: Path, title_marker: str, corner_markers: List[str], kind: str = "xray") -> None:
    """Create a realistic dark grayscale synthetic radiographic/CT/ultrasound test image."""
    w, h = 640, 480
    img = np.full((h, w), 14, dtype=np.uint8)
    if kind == "xray":
        # Synthetic thoracic silhouette (bright mediastinum + lung fields)
        cv2.ellipse(img, (w // 2, h // 2 + 10), (210, 175), 0, 0, 360, 58, -1)
        cv2.ellipse(img, (w // 2 - 82, h // 2), (65, 130), 0, 0, 360, 28, -1)
        cv2.ellipse(img, (w // 2 + 82, h // 2), (65, 130), 0, 0, 360, 28, -1)
        cv2.rectangle(img, (w // 2 - 22, h // 2 - 140), (w // 2 + 22, h // 2 + 150), 135, -1)
    elif kind == "ct":
        # Synthetic axial brain CT skull ring + parenchyma + ventricles
        cv2.ellipse(img, (w // 2, h // 2), (165, 195), 0, 0, 360, 200, 12)
        cv2.ellipse(img, (w // 2, h // 2), (150, 180), 0, 0, 360, 82, -1)
        cv2.ellipse(img, (w // 2 - 20, h // 2 - 10), (14, 42), 12, 0, 360, 24, -1)
        cv2.ellipse(img, (w // 2 + 20, h // 2 - 10), (14, 42), -12, 0, 360, 24, -1)
    else:
        # Synthetic ultrasound fan sector
        pts = np.array([[w // 2, 45], [110, 420], [w - 110, 420]], np.int32)
        cv2.fillPoly(img, [pts], 72)
        cv2.circle(img, (w // 2 + 25, 250), 42, 32, -1)

    img = cv2.GaussianBlur(img, (7, 7), 0)
    # Burn crisp white radiology/DICOM overlay markers into corners
    cv2.putText(img, title_marker, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 250, 2, cv2.LINE_AA)
    y_pos = 445
    for m in corner_markers:
        cv2.putText(img, m, (18, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 250, 2, cv2.LINE_AA)
        y_pos -= 34
    cv2.putText(img, "L", (w - 45, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 250, 2, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


def _gen_pdf_hba1c_chart(out_dir: Path) -> Dict:
    stem = "pdf_05_hba1c_chart"
    pdf_path = out_dir / f"{stem}.pdf"
    chart_png = out_dir / f"_{stem}_fig1.png"
    _make_hba1c_chart_png(chart_png)

    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm)
    styles = getSampleStyleSheet()
    lines = [
        "DIABETES CARE DIAGNOSTICS - GLYCEMIC TREND REPORT",
        "Patient Name: Anita Sharma | Patient ID: MRN-441208 | Report Date: 2026-12-01",
        "Latest HbA1c: 6.5% (Target < 7.0%) | Fasting Glucose: 96 mg/dL (70-100 mg/dL)",
        "Figure 1: Longitudinal HbA1c Trend Chart (2026)",
        "Clinical Note: Steady glycemic improvement on Metformin 500 mg twice daily.",
    ]
    story = [
        Paragraph(lines[0], styles["Heading2"]),
        Paragraph(lines[1], styles["Normal"]),
        Paragraph(lines[2], styles["Normal"]),
        Spacer(1, 10),
        RLImage(str(chart_png), width=155 * mm, height=80 * mm),
        Spacer(1, 4),
        Paragraph(lines[3], styles["Italic"]),
        Spacer(1, 8),
        Paragraph(lines[4], styles["Normal"]),
    ]
    doc.build(story)
    chart_png.unlink(missing_ok=True)
    entry = _save_gt(out_dir, stem, pdf_path.name, "\n".join(lines), "native_pdf")
    entry["expected_visuals"] = [{"asset_type": "chart_or_graph", "modality_hint": "chart", "expected_points": ["7.8%", "7.1%", "6.5%"]}]
    return entry


def _gen_pdf_radiology_xray_ct(out_dir: Path) -> Dict:
    stem = "pdf_06_radiology_xray_ct"
    pdf_path = out_dir / f"{stem}.pdf"
    xray_png = out_dir / f"_{stem}_xray.png"
    ct_png = out_dir / f"_{stem}_ct.png"
    _make_synthetic_scan_png(xray_png, "X-RAY PA", ["2026-12-01"], kind="xray")
    _make_synthetic_scan_png(ct_png, "CT-BRAIN", ["SLICE 14", "2026-12-01"], kind="ct")

    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm)
    styles = getSampleStyleSheet()
    lines = [
        "RADIOLOGY & IMAGING REPORT (FICTIONAL TEST SAMPLE)",
        "Patient Name: Vikram Rao | Patient ID: PT-2026-9901 | Exam Date: 2026-12-01",
        "Figure 1: Chest X-Ray PA View",
        "Figure 2: CT Brain Non-Contrast Scan",
        "Impression: Clear lung fields with no acute consolidation. No acute intracranial hemorrhage.",
    ]
    story = [
        Paragraph(lines[0], styles["Heading2"]),
        Paragraph(lines[1], styles["Normal"]),
        Spacer(1, 8),
        RLImage(str(xray_png), width=110 * mm, height=82 * mm),
        Paragraph(lines[2], styles["Italic"]),
        Spacer(1, 10),
        RLImage(str(ct_png), width=110 * mm, height=82 * mm),
        Paragraph(lines[3], styles["Italic"]),
        Spacer(1, 10),
        Paragraph(lines[4], styles["Normal"]),
    ]
    doc.build(story)
    xray_png.unlink(missing_ok=True)
    ct_png.unlink(missing_ok=True)
    entry = _save_gt(out_dir, stem, pdf_path.name, "\n".join(lines), "native_pdf")
    entry["expected_visuals"] = [
        {"asset_type": "medical_imaging", "modality_hint": "xray"},
        {"asset_type": "medical_imaging", "modality_hint": "ct"},
    ]
    return entry


def _gen_docx_mixed_visuals(out_dir: Path) -> Dict:
    stem = "docx_04_mixed_visuals"
    path = out_dir / f"{stem}.docx"
    bar_png = out_dir / f"_{stem}_bar.png"
    us_png = out_dir / f"_{stem}_usg.png"
    _make_lipid_bar_chart_png(bar_png)
    _make_synthetic_scan_png(us_png, "USG ABDOMEN", ["2026-12-01"], kind="ultrasound")

    d = docx.Document()
    lines = [
        "PREVENTIVE HEALTH CHECKUP REPORT",
        "Patient Name: Meera Devi | Patient ID: UHID-2026-55201 | Report Date: 2026-12-01",
        "Figure 1: Lipid Profile Bar Chart",
        "Figure 2: Abdominal Ultrasound Sonography Scan",
        "Summary: Total Cholesterol 185 mg/dL, LDL 98 mg/dL, HDL 52 mg/dL. Normal liver echotexture.",
    ]
    d.add_paragraph(lines[0])
    d.add_paragraph(lines[1])
    d.add_picture(str(bar_png), width=Inches(5.2))
    d.add_paragraph(lines[2])
    d.add_picture(str(us_png), width=Inches(4.2))
    d.add_paragraph(lines[3])
    d.add_paragraph(lines[4])
    d.save(str(path))
    bar_png.unlink(missing_ok=True)
    us_png.unlink(missing_ok=True)
    entry = _save_gt(out_dir, stem, path.name, "\n".join(lines), "native_docx")
    entry["expected_visuals"] = [
        {"asset_type": "chart_or_graph", "modality_hint": "chart", "expected_points": ["185 mg/dL", "98 mg/dL"]},
        {"asset_type": "medical_imaging", "modality_hint": "ultrasound"},
    ]
    return entry

def generate_dataset(out_dir: Path) -> List[Dict]:
    """Generate the full Phase 1 synthetic digital medical dataset and manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict] = [
        _gen_pdf_prescription(out_dir),
        _gen_pdf_lab_report(out_dir),
        _gen_pdf_discharge_2page(out_dir),
        _gen_pdf_multicolumn(out_dir),
        _gen_docx_prescription(out_dir),
        _gen_docx_lab_report(out_dir),
        _gen_docx_discharge(out_dir),
        _gen_pdf_hba1c_chart(out_dir),
        _gen_pdf_radiology_xray_ct(out_dir),
        _gen_docx_mixed_visuals(out_dir),
    ]
    manifest.extend(_gen_image_cases(out_dir))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    target = Path(__file__).parent / "synthetic_data"
    items = generate_dataset(target)
    print(f"Generated {len(items)} synthetic Phase 1 documents in {target}")
