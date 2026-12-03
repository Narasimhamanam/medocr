"""Integration tests for FastAPI endpoints, JSON/PDF outputs, auth, and PHI-free logging."""

from __future__ import annotations

import logging
import tempfile
import time
import unittest
from pathlib import Path
from typing import List

from fastapi.testclient import TestClient

from eval.generate_synthetic import generate_dataset
from medocr.api import app
from medocr.config import get_settings


class _MemoryLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: List[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(self.format(record))


class TestAPIAndSecurity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="medocr_test_api_")
        cls.data_dir = Path(cls._tmp.name)
        generate_dataset(cls.data_dir)
        cls.client = TestClient(app)
        cls.api_key = get_settings().valid_api_keys[0]
        cls.headers = {"X-API-Key": cls.api_key}

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_health_and_ui(self) -> None:
        h = self.client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json()["status"], "ok")

        ui = self.client.get("/ui")
        self.assertEqual(ui.status_code, 200)
        self.assertIn("MedOCR", ui.text)

    def test_api_key_enforcement(self) -> None:
        pdf_bytes = (self.data_dir / "pdf_01_prescription.pdf").read_bytes()
        r_missing = self.client.post(
            "/v1/extract",
            files={"file": ("rx.pdf", pdf_bytes, "application/pdf")},
        )
        self.assertEqual(r_missing.status_code, 401)

        r_wrong = self.client.post(
            "/v1/extract",
            files={"file": ("rx.pdf", pdf_bytes, "application/pdf")},
            headers={"X-API-Key": "wrong-key"},
        )
        self.assertEqual(r_wrong.status_code, 403)

    def test_sync_extract_json_and_pdf_and_zero_phi_in_logs(self) -> None:
        logger = logging.getLogger("medocr")
        mem = _MemoryLogHandler()
        if logger.handlers:
            mem.setFormatter(logger.handlers[0].formatter)
        logger.addHandler(mem)
        try:
            pdf_bytes = (self.data_dir / "pdf_01_prescription.pdf").read_bytes()
            r_json = self.client.post(
                "/v1/extract",
                files={"file": ("rx.pdf", pdf_bytes, "application/pdf")},
                headers=self.headers,
            )
            self.assertEqual(r_json.status_code, 200)
            body = r_json.json()
            self.assertEqual(body["schema_version"], "1.0.0")
            self.assertEqual(body["engine_used"], "native_pdf")
            self.assertIn("Metformin 500 mg", body["full_text"])

            # Verify PDF output format
            r_pdf = self.client.post(
                "/v1/extract?output_format=pdf",
                files={"file": ("rx.pdf", pdf_bytes, "application/pdf")},
                headers=self.headers,
            )
            self.assertEqual(r_pdf.status_code, 200)
            self.assertEqual(r_pdf.headers["content-type"], "application/pdf")
            self.assertTrue(r_pdf.content.startswith(b"%PDF-"))

            # Verify ZERO PHI / raw document content appeared in any log record
            joined_logs = "\n".join(mem.records)
            for phi_sentinel in ("Ramesh Kumar", "UHID-AP-2026-00412", "Metformin", "Levothyroxine"):
                self.assertNotIn(phi_sentinel, joined_logs)
        finally:
            logger.removeHandler(mem)

    def test_evaluate_endpoint_with_ground_truth_and_overlay(self) -> None:
        img_bytes = (self.data_dir / "img_01_prescription_png.png").read_bytes()
        gt_text = (self.data_dir / "img_01_prescription_png.gt.txt").read_text(encoding="utf-8")
        r = self.client.post(
            "/v1/evaluate",
            files={"file": ("rx.png", img_bytes, "image/png")},
            data={"ground_truth": gt_text},
            headers=self.headers,
        )
        self.assertEqual(r.status_code, 200)
        payload = r.json()
        self.assertTrue(payload["evaluation"]["passes_95_gate"])
        self.assertGreaterEqual(payload["evaluation"]["critical_token_accuracy"], 0.95)
        self.assertTrue(payload["report_pdf_b64"])
        self.assertTrue(payload["overlays_png_b64"][0])

    def test_async_job_flow_json_and_pdf(self) -> None:
        docx_bytes = (self.data_dir / "docx_02_lab_report.docx").read_bytes()
        sub = self.client.post(
            "/v1/jobs",
            files={"file": ("lab.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
            headers=self.headers,
        )
        self.assertEqual(sub.status_code, 202)
        job_id = sub.json()["job_id"]

        final = None
        for _ in range(30):
            pol = self.client.get(f"/v1/jobs/{job_id}", headers=self.headers)
            self.assertEqual(pol.status_code, 200)
            final = pol.json()
            if final["status"] in ("completed", "failed"):
                break
            time.sleep(0.1)

        self.assertIsNotNone(final)
        assert final is not None
        self.assertEqual(final["status"], "completed")
        self.assertIn("MRN-330419", final["result"]["full_text"])

        pdf_resp = self.client.get(f"/v1/jobs/{job_id}/result.pdf", headers=self.headers)
        self.assertEqual(pdf_resp.status_code, 200)
        self.assertTrue(pdf_resp.content.startswith(b"%PDF-"))


if __name__ == "__main__":
    unittest.main()
