"""Unit tests for magic-byte MIME detection and PDF text-layer routing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from eval.generate_synthetic import generate_dataset
from medocr.router import UnsupportedMediaError, detect_mime_from_bytes, route_document
from medocr.schemas import SourceType


class TestRouter(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="medocr_test_router_")
        cls.data_dir = Path(cls._tmp.name)
        generate_dataset(cls.data_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_digital_pdf_routes_to_native_pdf(self) -> None:
        p = self.data_dir / "pdf_01_prescription.pdf"
        dec = route_document(p, p.read_bytes())
        self.assertEqual(dec.source_type, SourceType.DIGITAL_PDF)
        self.assertEqual(dec.engine_name, "native_pdf")

    def test_image_only_pdf_routes_to_tesseract(self) -> None:
        p = self.data_dir / "imgpdf_05_raster_rx.pdf"
        dec = route_document(p, p.read_bytes())
        self.assertEqual(dec.source_type, SourceType.IMAGE_PDF)
        self.assertEqual(dec.engine_name, "tesseract_ocr")

    def test_docx_routes_to_native_docx(self) -> None:
        p = self.data_dir / "docx_01_prescription.docx"
        dec = route_document(p, p.read_bytes())
        self.assertEqual(dec.source_type, SourceType.DOCX)
        self.assertEqual(dec.engine_name, "native_docx")

    def test_png_and_jpg_route_to_tesseract(self) -> None:
        for fname in ("img_01_prescription_png.png", "img_03_clinical_summary_jpg.jpg"):
            p = self.data_dir / fname
            dec = route_document(p, p.read_bytes())
            self.assertEqual(dec.source_type, SourceType.IMAGE)
            self.assertEqual(dec.engine_name, "tesseract_ocr")

    def test_spoofed_extension_uses_magic_bytes(self) -> None:
        png_bytes = (self.data_dir / "img_01_prescription_png.png").read_bytes()
        mime, ext = detect_mime_from_bytes(png_bytes)
        self.assertEqual(mime, "image/png")
        self.assertEqual(ext, ".png")

    def test_rejects_unsupported_bytes(self) -> None:
        with self.assertRaises(UnsupportedMediaError):
            detect_mime_from_bytes(b"plain text is not a supported Phase 1 binary")


if __name__ == "__main__":
    unittest.main()
