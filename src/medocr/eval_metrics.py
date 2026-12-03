"""Accuracy evaluation metrics: CER, WER, Critical-Token Recall/Precision, and Row Recall."""

from __future__ import annotations

import re
from collections import Counter
from typing import List, Optional, Tuple

from medocr.lexicon import (
    CLINICAL_FLAGS,
    COMMON_DRUGS,
    classify_token_criticality as _classify_lexicon,
)
from medocr.schemas import CriticalTokenDetail, EvaluationReport

DOSAGE_UNIT_RE = re.compile(
    r"\b\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?\s*"
    r"(?:pg/mL|ng/mL|mg/dL|g/dL|uIU/mL|µIU/mL|mIU/L|mmol/L|mEq/L|U/L|IU/L|mcg|µg|ug|mg|g|kg|mL|IU|mmHg|bpm|°C|°F|%)"
    r"(?=\s|$|[,;.)])",
    re.IGNORECASE,
)
REF_RANGE_RE = re.compile(
    r"(?:(?:<=|>=|≤|≥|<|>)\s*\d+(?:\.\d+)?|\b\d+(?:\.\d+)?\s*[-–]\s*\d+(?:\.\d+)?)"
    r"(?:\s*(?:pg/mL|ng/mL|mg/dL|g/dL|uIU/mL|mIU/L|mmol/L|mEq/L|U/L|x10\^3/uL|%|mmHg))?",
    re.IGNORECASE,
)
DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|\d{2}-[A-Za-z]{3}-\d{4}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},\s+\d{4})\b",
    re.IGNORECASE,
)
PATIENT_ID_RE = re.compile(
    r"\b(?:MRN|UHID|PID|PTID|PT|ADR|LAB|ACC|SDL|APMC)[-_][A-Z0-9-]{3,}\b",
    re.IGNORECASE,
)
GENOTYPE_TEXT_RE = re.compile(r"\b[eε][234]/[eε][234]\b", re.IGNORECASE)
UNIT_STANDALONE_RE = re.compile(
    r"\b(?:pg/mL|ng/mL|mg/dL|g/dL|uIU/mL|µIU/mL|mIU/L|mmol/L|mEq/L|U/L|IU/L|mmHg|bpm)\b"
)


def classify_token_criticality(token_text: str) -> Tuple[bool, Optional[str]]:
    """Backward-compatible wrapper returning (is_critical, category)."""
    is_crit, cat, _ = _classify_lexicon(token_text)
    return is_crit, cat


def normalize_text(text: str) -> str:
    """Normalize whitespace and common Unicode typography for fair text comparison."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", text).strip()


def _levenshtein(seq_a: List[str] | str, seq_b: List[str] | str) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        a_item = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if a_item == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_cer(reference: str, hypothesis: str) -> float:
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(ref, hyp) / len(ref)


def compute_wer(reference: str, hypothesis: str) -> float:
    ref_words = normalize_text(reference).split()
    hyp_words = normalize_text(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _levenshtein(ref_words, hyp_words) / len(ref_words)


def extract_critical_tokens(text: str) -> List[Tuple[str, str]]:
    """Extract all clinical critical tokens (excluding section numbers like '1.'-'5.')."""
    norm = normalize_text(text)
    found: List[Tuple[str, str]] = []
    seen_spans: List[Tuple[int, int]] = []

    def _add(pattern: re.Pattern[str], category: str) -> None:
        for m in pattern.finditer(norm):
            s, e = m.span()
            if any(not (e <= os_ or s >= oe) for os_, oe in seen_spans):
                continue
            seen_spans.append((s, e))
            found.append((m.group(0).strip(), category))

    _add(PATIENT_ID_RE, "patient_or_report_id")
    _add(DATE_RE, "date")
    _add(GENOTYPE_TEXT_RE, "genotype")
    _add(DOSAGE_UNIT_RE, "dosage_or_unit")
    _add(REF_RANGE_RE, "reference_range")
    _add(UNIT_STANDALONE_RE, "unit")

    for m in re.finditer(r"\b[A-Za-z]{3,}\b", norm):
        word = m.group(0)
        s, e = m.span()
        if any(not (e <= os_ or s >= oe) for os_, oe in seen_spans):
            continue
        if word.isupper() and word in CLINICAL_FLAGS:
            seen_spans.append((s, e))
            found.append((word, "clinical_flag"))
        elif word.lower() in COMMON_DRUGS:
            seen_spans.append((s, e))
            found.append((word, "drug_name"))

    return found


def _canonical_critical(token: str) -> str:
    """Case-sensitive for unit homoglyph preservation (mIU/L != mlU/L, uIU/mL != ulU/mL)."""
    t = normalize_text(token).replace("μ", "µ").replace(" ", "")
    return t


def _extract_data_rows(text: str) -> List[str]:
    """Identify substantive clinical data lines (lines containing a number, range, ID, or flag)."""
    rows: List[str] = []
    for raw in text.splitlines():
        line = normalize_text(raw)
        if len(line) < 6:
            continue
        if re.search(r"\d", line) or any(f in line.split() for f in CLINICAL_FLAGS):
            # Exclude pure section headings like "1. CSF Biomarkers"
            if re.match(r"^\d+\.\s+[A-Za-z ]+$", line):
                continue
            rows.append(line)
    return rows


def evaluate_extraction(
    reference: str,
    hypothesis: str,
    *,
    needs_human_review: bool = False,
) -> EvaluationReport:
    """Compute CER, WER, Critical-Token Recall & Precision, Row Recall, and Silent Omissions."""
    cer = compute_cer(reference, hypothesis)
    wer = compute_wer(reference, hypothesis)
    char_acc = max(0.0, 1.0 - cer)
    word_acc = max(0.0, 1.0 - wer)

    ref_critical = extract_critical_tokens(reference)
    hyp_critical = extract_critical_tokens(hypothesis)

    hyp_compact = _canonical_critical(hypothesis)
    hyp_compact_lower = hyp_compact.lower()

    details: List[CriticalTokenDetail] = []
    matched_recall = 0
    for tok, category in ref_critical:
        canon = _canonical_critical(tok)
        # Preserve exact case for units and clinical flags; case-insensitive for drug names/dates
        if category in ("unit", "dosage_or_unit", "clinical_flag"):
            is_match = canon in hyp_compact
        else:
            is_match = canon.lower() in hyp_compact_lower
        if is_match:
            matched_recall += 1
        details.append(CriticalTokenDetail(token=tok, category=category, matched=is_match))

    total_ref_crit = len(ref_critical)
    recall = (matched_recall / total_ref_crit) if total_ref_crit > 0 else 1.0

    # Critical-token precision: how many extracted critical tokens appear in reference
    ref_counter = Counter(
        _canonical_critical(t) if c in ("unit", "dosage_or_unit", "clinical_flag") else _canonical_critical(t).lower()
        for t, c in ref_critical
    )
    hyp_matched_prec = 0
    for tok, cat in hyp_critical:
        key = _canonical_critical(tok) if cat in ("unit", "dosage_or_unit", "clinical_flag") else _canonical_critical(tok).lower()
        if ref_counter[key] > 0:
            hyp_matched_prec += 1
            ref_counter[key] -= 1
    precision = (hyp_matched_prec / len(hyp_critical)) if hyp_critical else (1.0 if not ref_critical else 0.0)

    # Row recall: check what fraction of substantive ground-truth rows were recovered
    ref_rows = _extract_data_rows(reference)
    hyp_norm_lower = normalize_text(hypothesis).lower()
    rows_recovered = 0
    for r in ref_rows:
        # A row is recovered if >=80% of its non-trivial tokens appear in hypothesis
        r_tokens = [w for w in r.lower().split() if len(w) >= 2 or w.isdigit()]
        if not r_tokens:
            rows_recovered += 1
            continue
        hits = sum(1 for w in r_tokens if w in hyp_norm_lower)
        if hits / len(r_tokens) >= 0.80:
            rows_recovered += 1
    row_recall = (rows_recovered / len(ref_rows)) if ref_rows else 1.0

    missed = [d for d in details if not d.matched]
    # A silent omission occurs if critical tokens or rows were missed WITHOUT flagging human review
    has_omission = len(missed) > 0 or rows_recovered < len(ref_rows)
    silent_omissions = (len(missed) + (len(ref_rows) - rows_recovered)) if (has_omission and not needs_human_review) else 0

    passes = char_acc >= 0.95 and word_acc >= 0.95 and recall >= 0.95 and row_recall >= 0.95

    return EvaluationReport(
        cer=round(cer, 5),
        wer=round(wer, 5),
        char_accuracy=round(char_acc, 5),
        word_accuracy=round(word_acc, 5),
        critical_tokens_total=total_ref_crit,
        critical_tokens_matched=matched_recall,
        critical_token_recall=round(recall, 5),
        critical_token_precision=round(precision, 5),
        critical_token_accuracy=round(recall, 5),
        rows_expected=len(ref_rows),
        rows_recovered=rows_recovered,
        row_recall=round(row_recall, 5),
        silent_omissions=silent_omissions,
        missed_critical_tokens=missed,
        passes_95_gate=passes,
    )
