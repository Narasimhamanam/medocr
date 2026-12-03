"""Unit tests for NativePDFExtractor, NativeDOCXExtractor, and TesseractOCREngine."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from eval.generate_synthetic import generate_dataset
from medocr.pipeline import extract_document_path
from medocr.schemas import SourceType


class TestEngines(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="medocr_test_eng_")
        cls.data_dir = Path(cls._tmp.name)
        generate_dataset(cls.data_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_native_pdf_extracts_text_tables_and_bboxes(self) -> None:
        res = extract_document_path(self.data_dir / "pdf_02_lab_report.pdf")
        self.assertEqual(res.source_type, SourceType.DIGITAL_PDF)
        self.assertEqual(res.engine_used, "native_pdf")
        self.assertEqual(res.overall_confidence, 1.0)
        self.assertFalse(res.needs_human_review)
        self.assertIn("13.4", res.full_text)
        self.assertIn("MRN-849201", res.full_text)
        self.assertGreater(len(res.pages[0].tokens), 10)
        self.assertGreater(len(res.pages[0].tables), 0)
        for tok in res.pages[0].tokens:
            self.assertIsNotNone(tok.bbox)
            assert tok.bbox is not None
            self.assertGreaterEqual(tok.bbox.x0, 0.0)
            self.assertLessEqual(tok.bbox.x1, 1.0)

    def test_native_docx_extracts_headers_tables_and_footers(self) -> None:
        res = extract_document_path(self.data_dir / "docx_01_prescription.docx")
        self.assertEqual(res.source_type, SourceType.DOCX)
        self.assertEqual(res.engine_used, "native_docx")
        self.assertIn("CARE MEDICAL CENTER", res.full_text)
        self.assertIn("Amoxicillin", res.full_text)
        self.assertIn("500 mg", res.full_text)
        self.assertIn("Confidential Medical Record", res.full_text)
        self.assertEqual(len(res.pages[0].tables), 1)

    def test_tesseract_clean_image_extracts_dosages(self) -> None:
        res = extract_document_path(self.data_dir / "img_04_dosage_card_png.png")
        self.assertEqual(res.source_type, SourceType.IMAGE)
        self.assertEqual(res.engine_used, "tesseract_ocr")
        self.assertIn("Warfarin", res.full_text)
        self.assertIn("2.5 mg", res.full_text)
        self.assertIn("5 mg", res.full_text)
        self.assertIn("50 mg", res.full_text)
        self.assertGreater(res.overall_confidence, 0.85)


if __name__ == "__main__":
    unittest.main()
