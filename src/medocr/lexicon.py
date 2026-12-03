"""Clinical domain lexicon, compound critical-token binding, and plausibility checks."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from medocr.schemas import BoundingBox, Token

# Clinical drug lexicon (extensible in Phase 4)
COMMON_DRUGS = frozenset(
    {
        "metformin", "amoxicillin", "atorvastatin", "lisinopril", "amlodipine",
        "paracetamol", "acetaminophen", "azithromycin", "omeprazole", "pantoprazole",
        "levothyroxine", "losartan", "clopidogrel", "warfarin", "aspirin",
        "ceftriaxone", "ciprofloxacin", "insulin", "glargine", "glimepiride",
        "ibuprofen", "diclofenac", "metoprolol", "telmisartan", "rosuvastatin",
        "prednisolone", "salbutamol", "montelukast", "cetirizine", "doxycycline",
        "gabapentin", "furosemide", "donepezil", "memantine", "rivastigmine",
    }
)

# Valid clinical measurement units (case-sensitive canonical map -> lowercase lookup)
CLINICAL_UNITS = frozenset(
    {
        "pg/mL", "ng/mL", "mg/dL", "g/dL", "uIU/mL", "µIU/mL", "mIU/L", "IU/L",
        "U/L", "mmol/L", "mEq/L", "umol/L", "µmol/L", "mg", "mcg", "µg", "ug",
        "g", "kg", "mL", "L", "IU", "mmHg", "bpm", "°C", "°F", "%", "x10^3/uL",
        "cells/uL", "fL", "pg",
    }
)
CLINICAL_UNITS_LOWER = frozenset(u.lower() for u in CLINICAL_UNITS)

# Known OCR homoglyph corruptions of clinical units (never auto-silently fixed; flagged!)
SUSPECTED_UNIT_HOMOGLYPHS: Dict[str, str] = {
    "mlU/L": "mIU/L",
    "m1U/L": "mIU/L",
    "ulU/mL": "uIU/mL",
    "u1U/mL": "uIU/mL",
    "ulU/L": "uIU/L",
    "pg/m1": "pg/mL",
    "pg/ml": "pg/mL",
    "ng/m1": "ng/mL",
    "mg/d1": "mg/dL",
    "g/d1": "g/dL",
    "mEq/1": "mEq/L",
    "mmol/1": "mmol/L",
}

CLINICAL_FLAGS = frozenset(
    {
        "HIGH", "LOW", "NORMAL", "ABNORMAL", "CRITICAL",
        "POSITIVE", "NEGATIVE", "BORDERLINE", "INFO",
    }
)

# Regex patterns
SECTION_NUM_RE = re.compile(r"^\d{1,2}\.$")
GENOTYPE_RE = re.compile(r"^[eε][234]/[eε][234]$", re.IGNORECASE)
PATIENT_OR_REPORT_ID_RE = re.compile(
    r"^(?:MRN|UHID|PID|PTID|PT|ADR|LAB|ACC|SDL|APMC)[-_][A-Z0-9-]{3,}$",
    re.IGNORECASE,
)
DATE_TOKEN_RE = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|\d{2}-[A-Za-z]{3}-\d{4})$",
    re.IGNORECASE,
)
BOUND_RANGE_RE = re.compile(
    r"^(?:(?:<=|>=|≤|≥|<|>)\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*[-–]\s*\d+(?:\.\d+)?)$"
)
VALUE_UNIT_RE = re.compile(
    r"^\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?\s*"
    r"(?:pg/mL|ng/mL|mg/dL|g/dL|uIU/mL|µIU/mL|mIU/L|mmol/L|mEq/L|U/L|IU/L|mcg|µg|ug|mg|g|kg|mL|IU|mmHg|bpm|°C|°F|%)$",
    re.IGNORECASE,
)
PURE_NUMERIC_RE = re.compile(r"^\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?$")
INEQUALITY_OP_RE = re.compile(r"^(?:<=|>=|≤|≥|<|>)$")


def check_unit_homoglyph(token_text: str) -> Optional[str]:
    """Return suggested valid clinical unit if token is a known OCR homoglyph."""
    clean = token_text.strip(".,;:()[]{}")
    # Exact case-sensitive check first (catches 'ulU/mL' vs 'uIU/mL' and 'mlU/L' vs 'mIU/L')
    if clean in SUSPECTED_UNIT_HOMOGLYPHS and clean not in CLINICAL_UNITS:
        return SUSPECTED_UNIT_HOMOGLYPHS[clean]
    return None


def classify_token_criticality(
    token_text: str,
    *,
    is_line_start: bool = False,
) -> Tuple[bool, Optional[str], Optional[str]]:
    """
    Classify a single (possibly bound) token.
    Returns: (is_critical, critical_category, plausibility_warning)
    """
    raw = token_text.strip()
    if not raw:
        return False, None, None

    # Exclude section numbers like "1.", "2.", "5." from being false-positive criticals!
    if SECTION_NUM_RE.match(raw):
        return False, None, None

    clean = raw.strip(".,;:()[]{}")
    if not clean:
        return False, None, None

    # Check suspected homoglyph units (always critical AND flagged for review!)
    homoglyph_hint = check_unit_homoglyph(clean)
    if homoglyph_hint:
        return (
            True,
            "unit",
            f"Suspected unit homoglyph '{clean}' (expected '{homoglyph_hint}').",
        )

    if clean in CLINICAL_UNITS or clean.lower() in CLINICAL_UNITS_LOWER:
        # Avoid flagging single letter 'g' or 'L' unless attached to a number
        if len(clean) >= 2 or clean == "%":
            return True, "unit", None

    if clean.upper() in CLINICAL_FLAGS and clean.isupper():
        return True, "clinical_flag", None

    if GENOTYPE_RE.match(clean):
        return True, "genotype", None

    if PATIENT_OR_REPORT_ID_RE.match(clean):
        return True, "patient_or_report_id", None

    if DATE_TOKEN_RE.match(clean):
        return True, "date", None

    if BOUND_RANGE_RE.match(clean):
        return True, "reference_range", None

    if VALUE_UNIT_RE.match(clean):
        return True, "dosage_or_unit", None

    if clean.lower() in COMMON_DRUGS:
        return True, "drug_name", None

    if PURE_NUMERIC_RE.match(clean):
        # Avoid flagging standalone small section integers at line start without decimal/unit
        if is_line_start and clean.isdigit() and len(clean) == 1:
            return False, None, None
        return True, "numeric_value", None

    return False, None, None


def _merge_bboxes(boxes: List[Optional[BoundingBox]]) -> Optional[BoundingBox]:
    valid = [b for b in boxes if b is not None]
    if not valid:
        return None
    return BoundingBox(
        x0=min(b.x0 for b in valid),
        y0=min(b.y0 for b in valid),
        x1=max(b.x1 for b in valid),
        y1=max(b.y1 for b in valid),
    )


def bind_compound_tokens(
    tokens: List[Token],
    *,
    confidence_threshold: float,
    critical_token_threshold: float,
) -> Tuple[List[Token], List[str]]:
    """
    Bind adjacent tokens into clinically atomic units:
      - '<' + '0.080' -> '< 0.080' (reference_range)
      - '200' + '-' + '900' -> '200 - 900' (reference_range)
      - '500' + 'mg' -> '500 mg' (dosage_or_unit)
    Preserves minimum confidence across merged parts so a low-conf operator flags the unit.
    """
    bound: List[Token] = []
    warnings: List[str] = []
    i = 0
    n = len(tokens)

    def _same_line(a: Token, b: Token) -> bool:
        if a.bbox is None or b.bbox is None:
            return True
        cy_a = (a.bbox.y0 + a.bbox.y1) / 2.0
        cy_b = (b.bbox.y0 + b.bbox.y1) / 2.0
        h_max = max(a.bbox.y1 - a.bbox.y0, b.bbox.y1 - b.bbox.y0, 0.005)
        gap_x = b.bbox.x0 - a.bbox.x1
        return abs(cy_a - cy_b) <= h_max * 0.8 and -0.01 <= gap_x <= 0.06

    while i < n:
        t0 = tokens[i]
        # Pattern 1: inequality operator + number (e.g., "<" + "0.080", ">" + "600", "(<" + "26)")
        if (
            i + 1 < n
            and INEQUALITY_OP_RE.match(t0.text.lstrip("("))
            and PURE_NUMERIC_RE.match(tokens[i + 1].text.rstrip("),;"))
            and _same_line(t0, tokens[i + 1])
        ):
            t1 = tokens[i + 1]
            merged_text = f"{t0.text} {t1.text}"
            conf = min(t0.confidence, t1.confidence)
            needs_rev = conf < critical_token_threshold or t0.needs_human_review or t1.needs_human_review
            bound.append(
                Token(
                    text=merged_text,
                    bbox=_merge_bboxes([t0.bbox, t1.bbox]),
                    confidence=conf,
                    is_critical=True,
                    critical_category="reference_range",
                    needs_human_review=needs_rev,
                )
            )
            i += 2
            continue

        # Pattern 2: number + '-' + number (e.g., "200" + "-" + "900", "0.4" + "-" + "4.0")
        if (
            i + 2 < n
            and PURE_NUMERIC_RE.match(t0.text)
            and tokens[i + 1].text in ("-", "–")
            and PURE_NUMERIC_RE.match(tokens[i + 2].text.rstrip("),;"))
            and _same_line(t0, tokens[i + 1])
            and _same_line(tokens[i + 1], tokens[i + 2])
        ):
            t1, t2 = tokens[i + 1], tokens[i + 2]
            merged_text = f"{t0.text} - {t2.text}"
            conf = min(t0.confidence, t1.confidence, t2.confidence)
            needs_rev = conf < critical_token_threshold or any(
                x.needs_human_review for x in (t0, t1, t2)
            )
            bound.append(
                Token(
                    text=merged_text,
                    bbox=_merge_bboxes([t0.bbox, t1.bbox, t2.bbox]),
                    confidence=conf,
                    is_critical=True,
                    critical_category="reference_range",
                    needs_human_review=needs_rev,
                )
            )
            i += 3
            continue

        # Pattern 3: number + clinical unit (or suspected homoglyph unit)
        if (
            i + 1 < n
            and PURE_NUMERIC_RE.match(t0.text)
            and _same_line(t0, tokens[i + 1])
            and (
                tokens[i + 1].text.strip(".,;:()") in CLINICAL_UNITS
                or check_unit_homoglyph(tokens[i + 1].text) is not None
            )
        ):
            t1 = tokens[i + 1]
            merged_text = f"{t0.text} {t1.text}"
            conf = min(t0.confidence, t1.confidence)
            homoglyph = check_unit_homoglyph(t1.text)
            needs_rev = (
                conf < critical_token_threshold
                or t0.needs_human_review
                or t1.needs_human_review
                or homoglyph is not None
            )
            if homoglyph:
                warnings.append(
                    f"Suspected unit homoglyph in '{merged_text}' (expected '{homoglyph}')."
                )
            bound.append(
                Token(
                    text=merged_text,
                    bbox=_merge_bboxes([t0.bbox, t1.bbox]),
                    confidence=conf,
                    is_critical=True,
                    critical_category="dosage_or_unit",
                    needs_human_review=needs_rev,
                )
            )
            i += 2
            continue

        # Single token: re-check homoglyph warning
        homoglyph = check_unit_homoglyph(t0.text)
        if homoglyph:
            warnings.append(
                f"Suspected unit homoglyph '{t0.text}' (expected '{homoglyph}')."
            )
            t0.is_critical = True
            t0.critical_category = "unit"
            t0.needs_human_review = True
        bound.append(t0)
        i += 1

    return bound, warnings


def check_genotype_plausibility(test_name: str, result_value: str) -> Optional[str]:
    """Flag implausible APOE / genotype cell values (e.g. 'veses fe' instead of 'e3/e4')."""
    if "apoe" in test_name.lower() or "genotype" in test_name.lower():
        val = result_value.strip()
        if not val or not GENOTYPE_RE.match(val):
            return f"Implausible genotype value '{val}' for '{test_name}' (expected pattern like e3/e4)."
    return None
