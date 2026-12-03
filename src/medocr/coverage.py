"""Ink-vs-text coverage detector and clinical lab-report required-field verifier."""

from __future__ import annotations

import re
from typing import List, Tuple

import cv2
import numpy as np

from medocr.schemas import BoundingBox, ExtractedTable, Token


def compute_ink_coverage(
    img_bgr: np.ndarray,
    tokens: List[Token],
    excluded_boxes: List[BoundingBox] | None = None,
) -> Tuple[float, List[BoundingBox]]:
    """
    Compare detected non-grid text ink against OCR token bounding boxes.
    Returns: (content_coverage [0..1], unread_region_bboxes)
    """
    h, w = img_bgr.shape[:2]
    if h == 0 or w == 0:
        return 1.0, []

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Standard dark ink on light paper
    dark_ink = (gray < 185).astype(np.uint8) * 255

    # 2. Remove large dark filled regions (e.g. navy table headers) from dark_ink
    #    and extract their white foreground text instead!
    dark_fill_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 15))
    dark_banners = cv2.morphologyEx(dark_ink, cv2.MORPH_OPEN, dark_fill_kernel)
    banner_mask = cv2.dilate(dark_banners, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    light_text_in_banners = cv2.bitwise_and(
        (gray > 180).astype(np.uint8) * 255, banner_mask
    )

    non_banner_dark = cv2.bitwise_and(dark_ink, cv2.bitwise_not(banner_mask))
    text_ink = cv2.bitwise_or(non_banner_dark, light_text_in_banners)

    # 3. Strip thin table grid lines (horizontal and vertical) so borders aren't counted as unread text
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 18), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, h // 40)))
    h_lines = cv2.morphologyEx(text_ink, cv2.MORPH_OPEN, h_kernel)
    v_lines = cv2.morphologyEx(text_ink, cv2.MORPH_OPEN, v_kernel)
    grid = cv2.dilate(cv2.bitwise_or(h_lines, v_lines), np.ones((3, 3), np.uint8))
    clean_ink = cv2.bitwise_and(text_ink, cv2.bitwise_not(grid))
    if excluded_boxes:
        for eb in excluded_boxes:
            ex0, ey0 = max(0, int(eb.x0 * w) - 4), max(0, int(eb.y0 * h) - 4)
            ex1, ey1 = min(w, int(eb.x1 * w) + 4), min(h, int(eb.y1 * h) + 4)
            cv2.rectangle(clean_ink, (ex0, ey0), (ex1, ey1), 0, thickness=-1)

    # 4. Build coverage mask from extracted OCR token bounding boxes (padded slightly)
    covered_mask = np.zeros((h, w), dtype=np.uint8)
    pad_x = max(6, int(w * 0.004))
    pad_y = max(5, int(h * 0.003))
    for tok in tokens:
        if tok.bbox is None:
            continue
        x0 = max(0, int(tok.bbox.x0 * w) - pad_x)
        y0 = max(0, int(tok.bbox.y0 * h) - pad_y)
        x1 = min(w, int(tok.bbox.x1 * w) + pad_x)
        y1 = min(h, int(tok.bbox.y1 * h) + pad_y)
        cv2.rectangle(covered_mask, (x0, y0), (x1, y1), 255, thickness=-1)

    total_ink_px = int((clean_ink > 0).sum())
    if total_ink_px < 100:
        return 1.0, []

    covered_ink_px = int(((clean_ink > 0) & (covered_mask > 0)).sum())
    coverage = min(1.0, max(0.0, covered_ink_px / total_ink_px))

    # 5. Group uncovered ink pixels into line-level clusters to pinpoint unread regions
    uncovered_ink = cv2.bitwise_and(clean_ink, cv2.bitwise_not(covered_mask))
    # Dilate horizontally to group letters of an unread word/row
    cluster_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(18, w // 70), max(5, h // 350)))
    clusters = cv2.dilate(uncovered_ink, cluster_kernel, iterations=1)
    contours, _ = cv2.findContours(clusters, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    unread_regions: List[BoundingBox] = []
    min_cluster_ink = max(120, int(w * 0.08))
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        # Ignore tiny punctuation/noise or razor-thin line remnants
        if cw < 24 or ch < 8:
            continue
        roi_ink = int((uncovered_ink[y : y + ch, x : x + cw] > 0).sum())
        if roi_ink < min_cluster_ink:
            continue
        unread_regions.append(
            BoundingBox(
                x0=round(max(0.0, x / w), 5),
                y0=round(max(0.0, y / h), 5),
                x1=round(min(1.0, (x + cw) / w), 5),
                y1=round(min(1.0, (y + ch) / h), 5),
            )
        )
    unread_regions.sort(key=lambda b: (b.y0, b.x0))
    return round(coverage, 4), unread_regions


LAB_REPORT_SIGNAL_RE = re.compile(
    r"\b(?:biomarker|laboratory|diagnostics|reference\s+range|specimen|biochemistry|hematology|lipid\s+profile|lab\s+report)\b",
    re.IGNORECASE,
)
PATIENT_NAME_RE = re.compile(r"\bpatient\s*name\b|\bpatient\s*:\s*[A-Za-z]|(?:^|\n|\|)\s*name\s*[:|]?\s+[A-Z][a-z]+", re.IGNORECASE)
PATIENT_ID_RE = re.compile(
    r"\b(?:patient\s*id|uhid|mrn|pid|report\s*id|lab\s*accession)\b|\b(?:PT|UHID|MRN|PID|ADR|LAB)[-_][A-Z0-9-]{3,}",
    re.IGNORECASE,
)
DATE_FIELD_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|\d{2}-[A-Za-z]{3}-\d{4})\b",
    re.IGNORECASE,
)
RESULT_VALUE_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:pg/mL|ng/mL|mg/dL|g/dL|uIU/mL|mIU/L|mmol/L|mEq/L|mg|mcg|µg|%)\b",
    re.IGNORECASE,
)


def check_required_lab_fields(full_text: str, tables: List[ExtractedTable]) -> List[str]:
    """
    For lab/diagnostic reports, verify core clinical fields were recovered:
    patient name, patient/report ID, collection/report date, and >=1 result row.
    """
    if not LAB_REPORT_SIGNAL_RE.search(full_text):
        return []

    missing: List[str] = []
    if not PATIENT_NAME_RE.search(full_text):
        missing.append("patient_name")
    if not PATIENT_ID_RE.search(full_text):
        missing.append("patient_id")
    if not DATE_FIELD_RE.search(full_text):
        missing.append("collection_or_report_date")

    has_structured_results = any(len(t.structured_rows) > 0 for t in tables)
    has_text_results = bool(RESULT_VALUE_RE.search(full_text))
    if not (has_structured_results or has_text_results):
        missing.append("result_rows")
    return missing
