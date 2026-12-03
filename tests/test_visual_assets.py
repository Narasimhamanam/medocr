"""Unit & integration tests for Phase 1c embedded charts, graphs, and medical scans."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from eval.generate_synthetic import generate_dataset
from medocr.api import app
from medocr.config import get_settings
from medocr.pipeline import extract_document_path
from medocr.schemas import VisualAssetType


class TestVisualAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="medocr_test_vis_")
        cls.data_dir = Path(cls._tmp.name)
        generate_dataset(cls.data_dir)
        cls.client = TestClient(app)
        cls.headers = {"X-API-Key": get_settings().valid_api_keys[0]}

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_pdf_embedded_chart_extraction_and_data_points(self) -> None:
        res = extract_document_path(self.data_dir / "pdf_05_hba1c_chart.pdf")
        self.assertEqual(res.visual_assets_total, 1)
        self.assertEqual(res.charts_count, 1)
        self.assertEqual(res.medical_images_count, 0)
        va = res.pages[0].visual_assets[0]
        self.assertEqual(va.asset_type, VisualAssetType.CHART_OR_GRAPH)
        self.assertIsNotNone(va.caption)
        assert va.caption is not None
        self.assertIn("HbA1c", va.caption)
        self.assertIn("7.8%", va.extracted_text)
        self.assertIn("6.5%", va.extracted_text)
        self.assertGreaterEqual(len(va.chart_data_points), 3)

    def test_pdf_radiology_xray_and_ct_classification_and_safety_flag(self) -> None:
        res = extract_document_path(self.data_dir / "pdf_06_radiology_xray_ct.pdf")
        self.assertEqual(res.visual_assets_total, 2)
        self.assertEqual(res.medical_images_count, 2)
        self.assertTrue(res.needs_human_review)

        visuals = res.pages[0].visual_assets
        modalities = [v.modality_hint for v in visuals]
        self.assertIn("xray", modalities)
        self.assertIn("ct", modalities)
        for v in visuals:
            self.assertEqual(v.asset_type, VisualAssetType.MEDICAL_IMAGING)
            self.assertTrue(v.requires_clinician_visual_review)
            self.assertIsNotNone(v.safety_notice)
            self.assertTrue(v.image_png_b64)

    def test_docx_mixed_bar_chart_and_ultrasound(self) -> None:
        res = extract_document_path(self.data_dir / "docx_04_mixed_visuals.docx")
        self.assertEqual(res.visual_assets_total, 2)
        self.assertEqual(res.charts_count, 1)
        self.assertEqual(res.medical_images_count, 1)
        self.assertTrue(res.needs_human_review)

        types = {v.asset_type for v in res.pages[0].visual_assets}
        self.assertEqual(types, {VisualAssetType.CHART_OR_GRAPH, VisualAssetType.MEDICAL_IMAGING})

    def test_api_evaluate_and_pdf_report_with_radiology_pdf(self) -> None:
        pdf_bytes = (self.data_dir / "pdf_06_radiology_xray_ct.pdf").read_bytes()
        r = self.client.post(
            "/v1/evaluate",
            files={"file": ("rad.pdf", pdf_bytes, "application/pdf")},
            headers=self.headers,
        )
        self.assertEqual(r.status_code, 200)
        payload = r.json()
        self.assertEqual(payload["result"]["medical_images_count"], 2)
        self.assertTrue(payload["overlays_png_b64"][0])
        self.assertTrue(payload["report_pdf_b64"])


    def test_standalone_raw_ct_scan_skips_document_ocr_and_emits_zero_gibberish(self) -> None:
        from eval.generate_synthetic import _make_synthetic_scan_png
        scan_path = self.data_dir / "standalone_ct_brain.png"
        _make_synthetic_scan_png(scan_path, "CT-BRAIN", ["SLICE 14", "2026-12-01"], kind="ct")
        res = extract_document_path(scan_path)
        self.assertEqual(res.medical_images_count, 1)
        self.assertEqual(sum(len(p.tokens) for p in res.pages), 0)
        self.assertTrue(res.needs_human_review)
        va = res.pages[0].visual_assets[0]
        self.assertEqual(va.asset_type, VisualAssetType.MEDICAL_IMAGING)
        self.assertEqual(va.modality_hint, "ct")
        self.assertTrue(va.requires_clinician_visual_review)

    def test_all_in_one_pdf_text_table_chart_and_ct_scan(self) -> None:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
        from eval.generate_synthetic import _make_hba1c_chart_png, _make_synthetic_scan_png

        chart_p = self.data_dir / "_combo_chart.png"
        ct_p = self.data_dir / "_combo_ct.png"
        pdf_p = self.data_dir / "pdf_07_all_in_one.pdf"
        _make_hba1c_chart_png(chart_p)
        _make_synthetic_scan_png(ct_p, "CT-BRAIN", ["2026-12-01"], kind="ct")

        doc = SimpleDocTemplate(str(pdf_p), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm)
        styles = getSampleStyleSheet()
        rows = [
            ["Test", "Result", "Unit", "Reference Range", "Flag"],
            ["HbA1c", "6.5", "%", "< 7.0", "NORMAL"],
            ["Fasting Glucose", "96", "mg/dL", "70 - 100", "NORMAL"],
        ]
        tbl = Table(rows, colWidths=[45 * mm, 24 * mm, 24 * mm, 40 * mm, 26 * mm])
        tbl.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey)]))
        story = [
            Paragraph("COMPREHENSIVE CLINICAL REPORT", styles["Heading2"]),
            Paragraph("Patient Name: Ravi Verma | Patient ID: MRN-700123 | Date: 2026-12-01", styles["Normal"]),
            Spacer(1, 6),
            tbl,
            Spacer(1, 8),
            RLImage(str(chart_p), width=115 * mm, height=58 * mm),
            Paragraph("Figure 1: Longitudinal HbA1c Trend Chart", styles["Italic"]),
            Spacer(1, 8),
            RLImage(str(ct_p), width=85 * mm, height=64 * mm),
            Paragraph("Figure 2: CT Brain Scan", styles["Italic"]),
        ]
        doc.build(story)

        res = extract_document_path(pdf_p)
        self.assertIn("MRN-700123", res.full_text)
        self.assertEqual(len(res.pages[0].tables), 1)
        self.assertEqual(len(res.pages[0].tables[0].structured_rows), 2)
        self.assertEqual(res.charts_count, 1)
        self.assertEqual(res.medical_images_count, 1)
        self.assertTrue(res.needs_human_review)

if __name__ == "__main__":
    unittest.main()
