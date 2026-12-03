"""
Self-hosted Tesseract 5 CPU OCR engine with:
- Automatic multi-page stacked-image splitting (P2-2)
- OpenCV morphological bordered-table detection + dark-header inversion + cell-by-cell OCR (P0-2)
- Non-table masked OCR + multi-PSM fallback for high coverage (P0-2)
- Compound critical-token binding + clinical lexicon plausibility checks (P1-1, P1-3)
- Ink-vs-text unread-region coverage audit (P0-1, P0-3)
- Strict hierarchical review-flag propagation from tokens -> blocks -> pages (P1-2)
"""

from __future__ import annotations

import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageOps

from medocr.config import get_settings
from medocr.coverage import compute_ink_coverage
from medocr.engines.base import BaseExtractor, parse_structured_lab_table
from medocr.lexicon import bind_compound_tokens, classify_token_criticality
from medocr.visuals import classify_and_analyze_visual, detect_embedded_scan_panels, is_standalone_medical_scan
from medocr.schemas import (
    BoundingBox,
    ExtractedTable,
    PageResult,
    SourceType,
    TextBlock,
    Token,
    VisualAsset,
)


def _clamp(val: float) -> float:
    return max(0.0, min(1.0, round(val, 5)))


def _cluster_coords(coords: np.ndarray, gap: int = 8) -> List[int]:
    if len(coords) == 0:
        return []
    groups: List[List[int]] = [[int(coords[0])]]
    for c in coords[1:]:
        ic = int(c)
        if ic - groups[-1][-1] <= gap:
            groups[-1].append(ic)
        else:
            groups.append([ic])
    return [int(np.mean(g)) for g in groups]


def split_stacked_pages(img_bgr: np.ndarray) -> List[np.ndarray]:
    """
    Detect tall multi-page stacked screenshots/exports (e.g., 2-page A4 PNG with H/W > 2.0)
    and split cleanly along full-width white bands near expected page intervals.
    """
    h, w = img_bgr.shape[:2]
    if w == 0 or (h / w) <= 2.0:
        return [img_bgr]

    # Estimate page count assuming ~A4/Letter aspect (~1.35 to 1.45)
    est_pages = max(2, int(round((h / w) / 1.414)))
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    row_min = gray.min(axis=1)

    split_ys = [0]
    for k in range(1, est_pages):
        target = int(h * k / est_pages)
        win_lo = max(split_ys[-1] + int(w * 0.5), target - int(h * 0.08))
        win_hi = min(h - int(w * 0.5), target + int(h * 0.08))
        if win_lo >= win_hi:
            continue
        # Pick the center of the widest pure-white band (>245) near target
        white_rows = np.where(row_min[win_lo:win_hi] >= 245)[0]
        if len(white_rows) > 10:
            # Find row closest to target within white band
            best_rel = int(white_rows[np.argmin(np.abs((win_lo + white_rows) - target))])
            split_ys.append(win_lo + best_rel)
        else:
            split_ys.append(target)
    split_ys.append(h)

    pages = [img_bgr[split_ys[i] : split_ys[i + 1], :] for i in range(len(split_ys) - 1)]
    return [p for p in pages if p.shape[0] > 100]


class TesseractOCREngine(BaseExtractor):
    """CPU-friendly, strictly self-hosted Tesseract 5 OCR engine."""

    name = "tesseract_ocr"

    def __init__(self) -> None:
        settings = get_settings()
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
        self._lang = settings.tesseract_lang
        try:
            self.version = f"tesseract-{pytesseract.get_tesseract_version()}"
        except Exception:
            self.version = "tesseract-unknown"

    def _detect_bordered_tables(
        self, gray: np.ndarray
    ) -> List[Tuple[int, int, int, int, List[int], List[int]]]:
        """Detect bordered grid tables and return (x, y, w, h, row_ys, col_xs) per table."""
        h, w = gray.shape[:2]
        inv = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 5
        )
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 18), 1))
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, h // 45)))
        h_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, h_kernel, iterations=2)
        v_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, v_kernel, iterations=2)
        grid = cv2.bitwise_or(h_lines, v_lines)
        grid_closed = cv2.dilate(
            grid, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=2
        )
        contours, _ = cv2.findContours(
            grid_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        tables: List[Tuple[int, int, int, int, List[int], List[int]]] = []
        for cnt in contours:
            tx, ty, tw, th = cv2.boundingRect(cnt)
            if tw < w * 0.40 or th < 55:
                continue
            h_proj = (h_lines[ty : ty + th, tx : tx + tw] > 0).sum(axis=1)
            v_proj = (v_lines[ty : ty + th, tx : tx + tw] > 0).sum(axis=0)
            ry = _cluster_coords(np.where(h_proj > tw * 0.45)[0], gap=8)
            cx = _cluster_coords(np.where(v_proj > th * 0.35)[0], gap=8)
            if len(ry) < 2 or len(cx) < 2:
                continue
            if ry[0] > 12:
                ry = [0] + ry
            if ry[-1] < th - 12:
                ry.append(th - 1)
            if cx[0] > 12:
                cx = [0] + cx
            if cx[-1] < tw - 12:
                cx.append(tw - 1)
            if len(ry) >= 3 and len(cx) >= 3:
                tables.append((tx, ty, tw, th, ry, cx))
        tables.sort(key=lambda item: item[1])
        return tables

    def _ocr_crop_words(
        self,
        crop_gray: np.ndarray,
        *,
        origin_x: int,
        origin_y: int,
        page_w: int,
        page_h: int,
        psm: int,
        scale: float,
        pad: int,
        confidence_threshold: float,
        critical_token_threshold: float,
    ) -> Tuple[List[Token], List[List[Token]], List[str]]:
        """Run pytesseract image_to_data on a preprocessed crop and map exact word bboxes to page."""
        work = crop_gray
        if work.mean() < 128:
            # Invert dark header banner cells (white text on navy/dark background)
            work = 255 - work
        if scale != 1.0:
            work = cv2.resize(
                work, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
            )
        if pad > 0:
            work = cv2.copyMakeBorder(
                work, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255
            )

        config = f"--oem 1 --psm {psm} -c preserve_interword_spaces=1"
        data = pytesseract.image_to_data(
            work, lang=self._lang, config=config, output_type=pytesseract.Output.DICT
        )

        # Group by line so we know line-start tokens (prevents section numbers like '1.' being critical)
        line_items: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
        n = len(data.get("text", []))
        for i in range(n):
            if (data["text"][i] or "").strip():
                key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
                line_items[key].append(i)

        all_tokens: List[Token] = []
        grouped_lines: List[List[Token]] = []
        warnings: List[str] = []

        for key in sorted(line_items.keys()):
            line_raw_tokens: List[Token] = []
            for pos, i in enumerate(line_items[key]):
                txt = (data["text"][i] or "").strip()
                raw_conf = float(data["conf"][i])
                # Keep unrounded 4-decimal float confidence (e.g. 0.9184, never rounded to 0.92!)
                conf = round(max(0.0, min(100.0, raw_conf)) / 100.0, 4)

                lx = (float(data["left"][i]) - pad) / scale
                ty = (float(data["top"][i]) - pad) / scale
                ww = float(data["width"][i]) / scale
                hh = float(data["height"][i]) / scale

                bbox = BoundingBox(
                    x0=_clamp((origin_x + max(0.0, lx)) / page_w),
                    y0=_clamp((origin_y + max(0.0, ty)) / page_h),
                    x1=_clamp((origin_x + max(0.0, lx + ww)) / page_w),
                    y1=_clamp((origin_y + max(0.0, ty + hh)) / page_h),
                )

                is_crit, crit_cat, warn = classify_token_criticality(
                    txt, is_line_start=(pos == 0)
                )
                tok_thresh = critical_token_threshold if is_crit else confidence_threshold
                needs_rev = conf < tok_thresh or bool(warn)
                if warn:
                    warnings.append(warn)

                line_raw_tokens.append(
                    Token(
                        text=txt,
                        bbox=bbox,
                        confidence=conf,
                        is_critical=is_crit,
                        critical_category=crit_cat,
                        needs_human_review=needs_rev,
                    )
                )

            bound, bind_warns = bind_compound_tokens(
                line_raw_tokens,
                confidence_threshold=confidence_threshold,
                critical_token_threshold=critical_token_threshold,
            )
            warnings.extend(bind_warns)
            all_tokens.extend(bound)
            if bound:
                grouped_lines.append(bound)

        return all_tokens, grouped_lines, warnings

    def _ocr_single_page_bgr(
        self,
        img_bgr: np.ndarray,
        page_number: int,
        *,
        confidence_threshold: float,
        critical_token_threshold: float,
        filename_hint: str = "",
    ) -> PageResult:
        h, w = img_bgr.shape[:2]

        # Pre-OCR Standalone Medical Scan Gate: never hallucinate document OCR on raw CT/X-ray/MRI!
        if is_standalone_medical_scan(img_bgr):
            asset = classify_and_analyze_visual(
                img_bgr,
                asset_id=f"p{page_number}_scan1",
                page_number=page_number,
                bbox=BoundingBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0),
                filename_hint=filename_hint,
                confidence_threshold=confidence_threshold,
            )
            marker_summary = (
                f"Burned-in markers: {', '.join(asset.burned_in_markers)}"
                if asset.burned_in_markers
                else "No burned-in markers detected."
            )
            reason = (
                f"Standalone medical imaging scan detected (modality: {asset.modality_hint}); "
                f"document OCR skipped to prevent hallucinated text. {marker_summary} "
                f"Clinician visual review required."
            )
            return PageResult(
                page_number=page_number,
                width=float(w),
                height=float(h),
                text=asset.extracted_text,
                mean_word_confidence=asset.confidence,
                confidence=asset.confidence,
                content_coverage=1.0,
                unread_regions=[],
                flagged_tokens_count=0,
                needs_human_review=True,
                review_reasons=[reason],
                blocks=[],
                tokens=[],
                tables=[],
                visual_assets=[asset],
            )

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        detected_tables = self._detect_bordered_tables(gray)
        extracted_tables: List[ExtractedTable] = []
        all_tokens: List[Token] = []
        blocks: List[TextBlock] = []
        review_reasons: List[str] = []

        # Mask out table regions so non-table OCR doesn't double-read or choke on grid lines
        non_table_gray = gray.copy()
        visual_assets: List[VisualAsset] = []
        visual_bboxes: List[BoundingBox] = []

        # Mixed-content image support: detect & mask embedded dark X-ray/CT/US panels before OCR
        for p_idx, (px, py, pw, ph) in enumerate(detect_embedded_scan_panels(img_bgr), start=1):
            crop = img_bgr[py : py + ph, px : px + pw]
            vbbox = BoundingBox(
                x0=_clamp(px / w), y0=_clamp(py / h),
                x1=_clamp((px + pw) / w), y1=_clamp((py + ph) / h),
            )
            va = classify_and_analyze_visual(
                crop,
                asset_id=f"p{page_number}_scan{p_idx}",
                page_number=page_number,
                bbox=vbbox,
                filename_hint=filename_hint,
                confidence_threshold=confidence_threshold,
            )
            visual_assets.append(va)
            visual_bboxes.append(vbbox)
            review_reasons.append(
                f"Embedded medical imaging ({va.modality_hint}) detected ({va.asset_id}): requires clinician visual review."
            )
            cv2.rectangle(non_table_gray, (px, py), (px + pw, py + ph), 255, thickness=-1)

        for tx, ty, tw, th, ry, cx in detected_tables:
            table_rows_text: List[List[str]] = []
            for r in range(len(ry) - 1):
                row_vals: List[str] = []
                row_tokens: List[Token] = []
                for c in range(len(cx) - 1):
                    cy0 = ty + ry[r] + 3
                    cy1 = ty + ry[r + 1] - 3
                    cx0 = tx + cx[c] + 3
                    cx1 = tx + cx[c + 1] - 3
                    if cy1 - cy0 < 8 or cx1 - cx0 < 8:
                        row_vals.append("")
                        continue
                    cell_gray = gray[cy0:cy1, cx0:cx1]
                    # Skip blank white cells quickly
                    if cell_gray.mean() > 252 and cell_gray.min() > 210:
                        row_vals.append("")
                        continue

                    cell_scale = 2.0 if (cy1 - cy0) < 90 else 1.5
                    # Single-line cell PSM 7; fallback to PSM 6 if multi-line or empty
                    c_tokens, _, c_warns = self._ocr_crop_words(
                        cell_gray,
                        origin_x=cx0,
                        origin_y=cy0,
                        page_w=w,
                        page_h=h,
                        psm=7,
                        scale=cell_scale,
                        pad=16,
                        confidence_threshold=confidence_threshold,
                        critical_token_threshold=critical_token_threshold,
                    )
                    if not c_tokens and (cell_gray.min() < 160 or cell_gray.mean() < 128):
                        c_tokens, _, c_warns = self._ocr_crop_words(
                            cell_gray,
                            origin_x=cx0,
                            origin_y=cy0,
                            page_w=w,
                            page_h=h,
                            psm=6,
                            scale=cell_scale,
                            pad=16,
                            confidence_threshold=confidence_threshold,
                            critical_token_threshold=critical_token_threshold,
                        )
                    review_reasons.extend(c_warns)
                    row_tokens.extend(c_tokens)
                    cell_text = " ".join(t.text for t in c_tokens).strip()
                    row_vals.append(cell_text)

                if any(row_vals):
                    table_rows_text.append(row_vals)
                    all_tokens.extend(row_tokens)
                    row_str = " ".join(v for v in row_vals if v)
                    row_conf = (
                        round(sum(t.confidence for t in row_tokens) / len(row_tokens), 4)
                        if row_tokens
                        else 0.0
                    )
                    row_bbox = BoundingBox(
                        x0=_clamp(tx / w),
                        y0=_clamp((ty + ry[r]) / h),
                        x1=_clamp((tx + tw) / w),
                        y1=_clamp((ty + ry[r + 1]) / h),
                    )
                    # P1-2: ANY flagged child token forces the block to need review!
                    row_flagged = (
                        any(t.needs_human_review for t in row_tokens)
                        or row_conf < confidence_threshold
                    )
                    blocks.append(
                        TextBlock(
                            text=row_str,
                            bbox=row_bbox,
                            confidence=row_conf,
                            block_type="table_row",
                            needs_human_review=row_flagged,
                        )
                    )

            if table_rows_text:
                t_bbox = BoundingBox(
                    x0=_clamp(tx / w),
                    y0=_clamp(ty / h),
                    x1=_clamp((tx + tw) / w),
                    y1=_clamp((ty + th) / h),
                )
                tbl, tbl_warns = parse_structured_lab_table(
                    page_number, table_rows_text, bbox=t_bbox
                )
                extracted_tables.append(tbl)
                review_reasons.extend(tbl_warns)

            # White out processed table box on non-table image
            cv2.rectangle(
                non_table_gray,
                (max(0, tx - 2), max(0, ty - 2)),
                (min(w, tx + tw + 2), min(h, ty + th + 2)),
                255,
                thickness=-1,
            )

        # Stage B: OCR remaining non-table text (headings, paragraphs, footers)
        non_table_scale = 2.0 if max(w, h) < 1800 else 1.0
        # Use PSM 3 (auto layout) when tables were masked out, else PSM 6 for clean single-column pages
        primary_psm = 3 if detected_tables else 6
        nt_tokens, nt_line_groups, nt_warns = self._ocr_crop_words(
            non_table_gray,
            origin_x=0,
            origin_y=0,
            page_w=w,
            page_h=h,
            psm=primary_psm,
            scale=non_table_scale,
            pad=0,
            confidence_threshold=confidence_threshold,
            critical_token_threshold=critical_token_threshold,
        )
        review_reasons.extend(nt_warns)
        all_tokens.extend(nt_tokens)

        for line_toks in nt_line_groups:
            line_text = " ".join(t.text for t in line_toks)
            line_conf = round(sum(t.confidence for t in line_toks) / len(line_toks), 4)
            boxes = [t.bbox for t in line_toks if t.bbox is not None]
            line_bbox = (
                BoundingBox(
                    x0=min(b.x0 for b in boxes),
                    y0=min(b.y0 for b in boxes),
                    x1=max(b.x1 for b in boxes),
                    y1=max(b.y1 for b in boxes),
                )
                if boxes
                else None
            )
            # P1-2: ANY flagged child token forces block review!
            block_flagged = (
                any(t.needs_human_review for t in line_toks)
                or line_conf < confidence_threshold
            )
            blocks.append(
                TextBlock(
                    text=line_text,
                    bbox=line_bbox,
                    confidence=line_conf,
                    block_type="line",
                    needs_human_review=block_flagged,
                )
            )

        # Sort all blocks and tokens in top-to-bottom, left-to-right reading order
        blocks.sort(key=lambda b: (b.bbox.y0 if b.bbox else 0.0, b.bbox.x0 if b.bbox else 0.0))
        all_tokens.sort(key=lambda t: (round(t.bbox.y0, 3) if t.bbox else 0.0, t.bbox.x0 if t.bbox else 0.0))
        full_text = "\n".join(b.text for b in blocks if b.text).strip()

        # P0-1 & P0-3: Ink-vs-Text Coverage Audit
        content_coverage, unread_regions = compute_ink_coverage(img_bgr, all_tokens, excluded_boxes=visual_bboxes)

        mean_word_conf = (
            round(sum(t.confidence for t in all_tokens) / len(all_tokens), 4)
            if all_tokens
            else 0.0
        )

        # P1-2: Consistent hierarchical review reasons covering ALL flagged tokens & unread regions
        flagged_crit = [t for t in all_tokens if t.is_critical and t.needs_human_review]
        flagged_gen = [t for t in all_tokens if (not t.is_critical) and t.needs_human_review]
        total_flagged = len(flagged_crit) + len(flagged_gen)

        if not all_tokens:
            review_reasons.append("No text detected on page.")
        if mean_word_conf < confidence_threshold:
            review_reasons.append(
                f"Mean word confidence {mean_word_conf:.2%} is below threshold {confidence_threshold:.0%}."
            )
        if total_flagged > 0:
            review_reasons.append(
                f"{total_flagged} token(s) flagged for review "
                f"({len(flagged_crit)} critical below {critical_token_threshold:.0%}, "
                f"{len(flagged_gen)} general below {confidence_threshold:.0%})."
            )
        if content_coverage < 0.90 or unread_regions:
            review_reasons.append(
                f"Content coverage {content_coverage:.1%}; {len(unread_regions)} unread dark-ink region(s) detected."
            )

        dedup_reasons = list(dict.fromkeys(review_reasons))

        return PageResult(
            page_number=page_number,
            width=float(w),
            height=float(h),
            text=full_text,
            mean_word_confidence=mean_word_conf,
            confidence=mean_word_conf,
            content_coverage=content_coverage,
            unread_regions=unread_regions,
            flagged_tokens_count=total_flagged,
            needs_human_review=bool(dedup_reasons),
            review_reasons=dedup_reasons,
            blocks=blocks,
            tokens=all_tokens,
            tables=extracted_tables,
            visual_assets=visual_assets,
        )

    def extract(
        self,
        file_path: Path,
        source_type: SourceType,
        *,
        confidence_threshold: float,
        critical_token_threshold: float,
    ) -> List[PageResult]:
        if source_type == SourceType.IMAGE_PDF:
            with tempfile.TemporaryDirectory(prefix="medocr_pdfimg_") as tmpdir:
                out_prefix = str(Path(tmpdir) / "page")
                subprocess.run(
                    ["pdftoppm", "-png", "-r", "300", str(file_path), out_prefix],
                    check=True,
                    capture_output=True,
                    timeout=60,
                )
                rendered = sorted(Path(tmpdir).glob("page-*.png"))
                pages: List[PageResult] = []
                for idx, img_path in enumerate(rendered, start=1):
                    bgr = cv2.imread(str(img_path))
                    if bgr is None:
                        continue
                    pages.append(
                        self._ocr_single_page_bgr(
                            bgr,
                            idx,
                            confidence_threshold=confidence_threshold,
                            critical_token_threshold=critical_token_threshold,
                        )
                    )
                return pages

        with Image.open(file_path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            bgr = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)

        split_imgs = split_stacked_pages(bgr)
        return [
            self._ocr_single_page_bgr(
                page_bgr,
                idx,
                confidence_threshold=confidence_threshold,
                critical_token_threshold=critical_token_threshold,
            )
            for idx, page_bgr in enumerate(split_imgs, start=1)
        ]
