"""
Self-hosted CPU extraction, classification, and OCR for embedded & standalone visual assets
in medical documents (charts/graphs, X-ray/CT/MRI/ultrasound scans, logos).
"""

from __future__ import annotations

import base64
import io
import re
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pytesseract
from PIL import Image

from medocr.schemas import BoundingBox, VisualAsset, VisualAssetType

IMAGING_SAFETY_NOTICE = (
    "Medical image extracted for clinician visual review only; "
    "automated OCR does not interpret or diagnose radiographic findings."
)

MODALITY_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("xray", re.compile(r"\b(?:x-?ray|chest\s+pa|radiograph|cxr|ap\s+view)\b", re.IGNORECASE)),
    ("ct", re.compile(r"\b(?:ct[-\s]?scan|ct[-\s]?brain|ct[-\s]?chest|computed\s+tomography|ncct|cect)\b", re.IGNORECASE)),
    ("mri", re.compile(r"\b(?:mri|magnetic\s+resonance|t1w|t2w|flair|dwi)\b", re.IGNORECASE)),
    ("ultrasound", re.compile(r"\b(?:ultrasound|usg|sonography|echocardiogram|doppler)\b", re.IGNORECASE)),
    ("ecg", re.compile(r"\b(?:ecg|ekg|electrocardiogram|25\s*mm/s|10\s*mm/mv)\b", re.IGNORECASE)),
]

CHART_CAPTION_RE = re.compile(
    r"\b(?:chart|graph|trend|plot|histogram|profile\s+over\s+time|longitudinal|bar\s+chart|line\s+graph)\b",
    re.IGNORECASE,
)
DATA_POINT_RE = re.compile(
    r"(?:(?:20\d{2}[-/]\d{2}(?:[-/]\d{2})?|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s*\d{2,4})\s*[:=-]?\s*)?"
    r"\b\d+(?:\.\d+)?\s*(?:%|mg/dL|g/dL|pg/mL|ng/mL|mIU/L|uIU/mL|mmHg|bpm|mg|mcg)(?=\s|$|[,;.)])",
    re.IGNORECASE,
)
MARKER_RE = re.compile(
    r"\b(?:FRONT|BACK|LEFT|RIGHT|SUPINE|PRONE|PA|AP|LAT|CT[-\s]?[A-Z]+|MRI[-\s]?[A-Z]+|X-?RAY|USG|kVp|mAs|SLICE\s*\d+|20\d{2}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)
CLEAN_MARKER_WORD_RE = re.compile(r"^(?:[LR]|[A-Za-z0-9][A-Za-z0-9./-]{1,24})$")


def _compute_image_stats(img_bgr: np.ndarray) -> Tuple[float, float, float]:
    """Return (dark_ratio, light_ratio, mean_rgb_chroma) immune to near-black HSV artifacts."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    dark_ratio = float((gray < 55).mean())
    light_ratio = float((gray > 215).mean())
    chroma = img_bgr.max(axis=2).astype(np.int16) - img_bgr.min(axis=2).astype(np.int16)
    mean_chroma = float(chroma.mean())
    return dark_ratio, light_ratio, mean_chroma


def is_standalone_medical_scan(img_bgr: np.ndarray) -> bool:
    """
    Pre-OCR gate: detect whether an entire uploaded image is a raw dark grayscale
    medical scan (CT, MRI, X-ray, ultrasound) rather than a text document.
    """
    h, w = img_bgr.shape[:2]
    if h < 120 or w < 120:
        return False
    dark_ratio, light_ratio, mean_chroma = _compute_image_stats(img_bgr)
    return dark_ratio >= 0.35 and light_ratio <= 0.38 and mean_chroma < 18.0


def detect_embedded_scan_panels(img_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """
    Detect large dark grayscale medical scan panels embedded inside a light-background
    mixed-content report screenshot (returns list of (x, y, w, h) pixel boxes).
    """
    h, w = img_bgr.shape[:2]
    page_area = h * w
    if page_area == 0:
        return []
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    dark_mask = (gray < 60).astype(np.uint8) * 255
    # Close internal anatomical gray structures inside the dark scan frame
    closed = cv2.morphologyEx(
        dark_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)),
        iterations=2,
    )
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    panels: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        box_area = cw * ch
        # Must be a substantial visual panel (4%..75% of page) and not a thin header bar
        if box_area < page_area * 0.04 or box_area > page_area * 0.75:
            continue
        if ch < 120 or cw < 120 or (cw / max(ch, 1)) > 4.5:
            continue
        crop = img_bgr[y : y + ch, x : x + cw]
        dr, lr, mc = _compute_image_stats(crop)
        if dr >= 0.30 and lr <= 0.40 and mc < 18.0:
            panels.append((x, y, cw, ch))
    panels.sort(key=lambda b: (b[1], b[0]))
    return panels


def _detect_modality_from_text(text: str) -> str:
    for mod, pat in MODALITY_PATTERNS:
        if pat.search(text):
            return mod
    return "unknown"


def _encode_thumbnail_b64(img_bgr: np.ndarray, max_dim: int = 720) -> str:
    h, w = img_bgr.shape[:2]
    scale = min(1.0, max_dim / max(h, w, 1))
    if scale < 1.0:
        img_bgr = cv2.resize(
            img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
        )
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _ocr_visual_text(
    img_bgr: np.ndarray,
    *,
    invert_dark: bool = False,
    psm: int = 6,
) -> Tuple[str, float]:
    """Run upscaled CPU Tesseract on an embedded chart or burned-in dark scan markers."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if invert_dark:
        # Isolate bright text glyphs while stripping large bright anatomical structures (skull/bone)
        _, thresh = cv2.threshold(gray, 155, 255, cv2.THRESH_BINARY)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=8)
        text_only = np.zeros_like(thresh)
        h_img, w_img = gray.shape[:2]
        max_glyph_dim = max(48, int(min(h_img, w_img) * 0.12))
        for lbl in range(1, num_labels):
            area = stats[lbl, cv2.CC_STAT_AREA]
            cw = stats[lbl, cv2.CC_STAT_WIDTH]
            ch = stats[lbl, cv2.CC_STAT_HEIGHT]
            if 10 <= area <= 3200 and 3 <= cw <= max_glyph_dim and 7 <= ch <= max_glyph_dim:
                text_only[labels == lbl] = 255
        work = 255 - text_only
        min_conf = 65.0
    else:
        work = gray
        min_conf = 45.0

    h, w = work.shape[:2]
    scale = 2.0 if max(h, w) < 1400 else 1.25
    work = cv2.resize(work, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    work = cv2.copyMakeBorder(work, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)

    data = pytesseract.image_to_data(
        work,
        lang="eng",
        config=f"--oem 1 --psm {psm}",
        output_type=pytesseract.Output.DICT,
    )
    words: List[str] = []
    confs: List[float] = []
    for txt, c in zip(data.get("text", []), data.get("conf", [])):
        t = (txt or "").strip()
        cf = float(c)
        if not t or cf < min_conf:
            continue
        if invert_dark and not CLEAN_MARKER_WORD_RE.match(t):
            continue
        words.append(t)
        confs.append(max(0.0, min(100.0, cf)) / 100.0)
    mean_conf = round(sum(confs) / len(confs), 4) if confs else 0.0
    return " ".join(words).strip(), mean_conf


def classify_and_analyze_visual(
    img_bgr: np.ndarray,
    *,
    asset_id: str,
    page_number: int,
    bbox: Optional[BoundingBox] = None,
    caption: Optional[str] = None,
    filename_hint: str = "",
    confidence_threshold: float = 0.85,
) -> VisualAsset:
    """
    Deterministically classify an embedded or standalone visual into:
      - chart_or_graph (light canvas, axes/bars/lines, readable numeric labels)
      - medical_imaging (dark grayscale radiographic distribution or imaging caption)
      - logo_or_signature (small decorative emblem/stamp)
      - other_figure
    Extracts chart text/data points OR burned-in radiology markers without ever diagnosing.
    """
    h, w = img_bgr.shape[:2]
    area = h * w
    caption_str = (caption or "").strip()

    if max(h, w) < 120 or area < 14000:
        return VisualAsset(
            asset_id=asset_id,
            page_number=page_number,
            asset_type=VisualAssetType.LOGO_OR_SIGNATURE,
            modality_hint="logo",
            bbox=bbox,
            width_px=w,
            height_px=h,
            caption=caption_str or None,
            confidence=1.0,
            requires_clinician_visual_review=False,
            needs_human_review=False,
            image_png_b64=_encode_thumbnail_b64(img_bgr, max_dim=240),
        )

    dark_ratio, light_ratio, mean_chroma = _compute_image_stats(img_bgr)
    modality_from_ctx = _detect_modality_from_text(f"{caption_str} {filename_hint}")

    is_medical_scan = (
        modality_from_ctx in ("xray", "ct", "mri", "ultrasound")
        or (dark_ratio >= 0.30 and light_ratio <= 0.42 and mean_chroma < 18.0)
    )
    is_chart = (
        (not is_medical_scan)
        and (
            CHART_CAPTION_RE.search(caption_str) is not None
            or modality_from_ctx == "ecg"
            or light_ratio >= 0.45
        )
    )

    if is_medical_scan:
        marker_text, conf = _ocr_visual_text(img_bgr, invert_dark=True, psm=11)
        combined_hint = f"{caption_str} {filename_hint} {marker_text}"
        modality = _detect_modality_from_text(combined_hint)
        markers = list(dict.fromkeys(m.group(0).strip() for m in MARKER_RE.finditer(marker_text)))

        clean_marker_text = " | ".join(markers)
        return VisualAsset(
            asset_id=asset_id,
            page_number=page_number,
            asset_type=VisualAssetType.MEDICAL_IMAGING,
            modality_hint=modality,
            bbox=bbox,
            width_px=w,
            height_px=h,
            caption=caption_str or None,
            extracted_text=clean_marker_text,
            burned_in_markers=markers,
            confidence=conf if marker_text else 1.0,
            requires_clinician_visual_review=True,
            needs_human_review=True,
            safety_notice=IMAGING_SAFETY_NOTICE,
            image_png_b64=_encode_thumbnail_b64(img_bgr),
        )

    if is_chart:
        chart_text, conf = _ocr_visual_text(img_bgr, invert_dark=False, psm=6)
        if len(chart_text) < 20:
            sparse_text, sparse_conf = _ocr_visual_text(img_bgr, invert_dark=False, psm=11)
            if len(sparse_text) > len(chart_text):
                chart_text, conf = sparse_text, sparse_conf

        data_points = list(
            dict.fromkeys(m.group(0).strip() for m in DATA_POINT_RE.finditer(chart_text))
        )
        modality = "ecg" if modality_from_ctx == "ecg" else "chart"
        needs_rev = (not chart_text) or (conf < confidence_threshold)

        return VisualAsset(
            asset_id=asset_id,
            page_number=page_number,
            asset_type=VisualAssetType.CHART_OR_GRAPH,
            modality_hint=modality,
            bbox=bbox,
            width_px=w,
            height_px=h,
            caption=caption_str or None,
            extracted_text=chart_text,
            chart_data_points=data_points,
            confidence=conf,
            requires_clinician_visual_review=True,
            needs_human_review=needs_rev,
            safety_notice="Chart/graph labels extracted via OCR; verify plotted values visually.",
            image_png_b64=_encode_thumbnail_b64(img_bgr),
        )

    fig_text, conf = _ocr_visual_text(img_bgr, invert_dark=False, psm=6)
    return VisualAsset(
        asset_id=asset_id,
        page_number=page_number,
        asset_type=VisualAssetType.OTHER_FIGURE,
        modality_hint="unknown",
        bbox=bbox,
        width_px=w,
        height_px=h,
        caption=caption_str or None,
        extracted_text=fig_text,
        confidence=conf if fig_text else 1.0,
        requires_clinician_visual_review=True,
        needs_human_review=bool(fig_text and conf < confidence_threshold),
        image_png_b64=_encode_thumbnail_b64(img_bgr),
    )


def find_nearest_caption(
    lines: List[Tuple[float, float, float, str]] | List[Tuple[float, str]],
    target_y0: float,
    target_y1: float,
    *,
    target_x0: float = 0.0,
    target_x1: float = 1.0,
) -> Optional[str]:
    """Match the closest caption segment directly below (or above) a figure with horizontal overlap."""
    max_dist = 0.08
    best_score = float("inf")
    best_text: Optional[str] = None
    caption_hint = re.compile(
        r"^(?:fig(?:ure)?\.?\s*\d*|chart|graph|scan|image|x-?ray|ct\b|mri\b|ultrasound|ecg)",
        re.IGNORECASE,
    )
    fig_cx = (target_x0 + target_x1) / 2.0
    for item in lines:
        if len(item) == 4:
            ly, lx0, lx1, text = item  # type: ignore[misc]
            # Require horizontal overlap with the figure box (prevents left/right column bleed!)
            overlap = min(lx1, target_x1) - max(lx0, target_x0)
            seg_cx = (lx0 + lx1) / 2.0
            if overlap < -0.03 and abs(seg_cx - fig_cx) > 0.25:
                continue
        else:
            ly, text = item  # type: ignore[misc]
        if len(text.strip()) < 3:
            continue
        is_below = ly >= target_y1 - 0.005
        is_above = ly <= target_y0 + 0.005
        if not (is_below or is_above):
            continue
        dist = (ly - target_y1) if is_below else (target_y0 - ly)
        if dist < -0.005 or dist > max_dist:
            continue
        dist = max(0.0, dist)
        pos_weight = 0.35 if is_below else 1.5
        hint_weight = 0.3 if caption_hint.search(text) else 1.0
        score = (dist + 0.004) * pos_weight * hint_weight
        if score < best_score:
            best_score = score
            best_text = text
    return best_text
