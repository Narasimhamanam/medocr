"""Unit tests for CER, WER, critical-token binding, domain lexicon, and silent omissions."""

from __future__ import annotations

import unittest

from medocr.coverage import check_required_lab_fields
from medocr.eval_metrics import compute_cer, compute_wer, evaluate_extraction
from medocr.lexicon import (
    bind_compound_tokens,
    check_genotype_plausibility,
    classify_token_criticality,
)
from medocr.schemas import BoundingBox, Token


class TestEvalMetricsAndLexicon(unittest.TestCase):
    def test_exact_match_is_perfect(self) -> None:
        ref = "Patient ID: UHID-2026-1001 | Metformin 500 mg twice daily | Date: 2026-11-20"
        report = evaluate_extraction(ref, ref)
        self.assertEqual(report.cer, 0.0)
        self.assertEqual(report.wer, 0.0)
        self.assertEqual(report.critical_token_recall, 1.0)
        self.assertEqual(report.silent_omissions, 0)
        self.assertTrue(report.passes_95_gate)

    def test_dosage_error_5mg_vs_50mg_fails_critical_token(self) -> None:
        ref = "Rx: Amlodipine 5 mg once daily for hypertension. Patient ID: MRN-112233."
        hyp = "Rx: Amlodipine 50 mg once daily for hypertension. Patient ID: MRN-112233."
        report = evaluate_extraction(ref, hyp, needs_human_review=False)
        self.assertLess(report.critical_token_recall, 1.0)
        self.assertGreater(report.silent_omissions, 0)
        self.assertLess(compute_cer(ref, hyp), 0.05)
        self.assertGreater(compute_wer(ref, hyp), 0.0)

    def test_section_numbers_are_not_critical_but_real_clinical_tokens_are(self) -> None:
        for sec in ("1.", "2.", "3.", "4.", "5."):
            is_crit, _, _ = classify_token_criticality(sec, is_line_start=True)
            self.assertFalse(is_crit, f"Section number {sec} should not be critical")

        for tok, expected_cat in [
            ("pg/mL", "unit"),
            ("HIGH", "clinical_flag"),
            ("LOW", "clinical_flag"),
            ("e3/e4", "genotype"),
            ("PT-000123", "patient_or_report_id"),
            ("ADR-2026-120201", "patient_or_report_id"),
        ]:
            is_crit, cat, _ = classify_token_criticality(tok)
            self.assertTrue(is_crit, f"{tok} must be critical")
            self.assertEqual(cat, expected_cat)

    def test_compound_binding_binds_inequality_and_number(self) -> None:
        t1 = Token(text="<", bbox=BoundingBox(x0=0.50, y0=0.20, x1=0.51, y1=0.22), confidence=0.90)
        t2 = Token(text="0.080", bbox=BoundingBox(x0=0.52, y0=0.20, x1=0.56, y1=0.22), confidence=0.98)
        bound, _ = bind_compound_tokens([t1, t2], confidence_threshold=0.85, critical_token_threshold=0.92)
        self.assertEqual(len(bound), 1)
        self.assertEqual(bound[0].text, "< 0.080")
        self.assertTrue(bound[0].is_critical)
        self.assertEqual(bound[0].critical_category, "reference_range")
        self.assertEqual(bound[0].confidence, 0.90)
        self.assertTrue(bound[0].needs_human_review)

    def test_domain_lexicon_flags_homoglyph_unit_and_bad_genotype(self) -> None:
        is_crit, cat, warn = classify_token_criticality("ulU/mL")
        self.assertTrue(is_crit)
        self.assertEqual(cat, "unit")
        self.assertIsNotNone(warn)

        geno_warn = check_genotype_plausibility("APOE Genotype", "veses fe")
        self.assertIsNotNone(geno_warn)
        self.assertIsNone(check_genotype_plausibility("APOE Genotype", "e3/e4"))

    def test_required_lab_fields_flags_missing_metadata(self) -> None:
        missing = check_required_lab_fields("DIAGNOSTIC BIOMARKER REPORT\nSome narrative only.", [])
        self.assertIn("patient_name", missing)
        self.assertIn("patient_id", missing)
        self.assertIn("collection_or_report_date", missing)
        self.assertIn("result_rows", missing)


if __name__ == "__main__":
    unittest.main()
