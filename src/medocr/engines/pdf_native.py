"""Native digital PDF extractor using pdfplumber (text, bboxes, tables, and embedded visuals)."""

from __future__ import annotations

import gc
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pdfplumber

from medocr.engines.base import BaseExtractor, parse_structured_lab_table
from medocr.lexicon import bind_compound_tokens, classify_token_criticality
from medocr.schemas import (
    BoundingBox,
    ExtractedTable,
    PageResult,
    SourceType,
    TextBlock,
    Token,
    VisualAsset,
    VisualAssetType,
)
from medocr.visuals import classify_and_analyze_visual, find_nearest_caption



import re

CID_BULLET_RE = re.compile(r"\(cid:127\)")


def _clean_pdf_text(text: str) -> str:
    return CID_BULLET_RE.sub("•", text)

def _clamp(val: float) -> float:
    return max(0.0, min(1.0, round(val, 5)))


def _render_pdf_page_bgr(pdf_path: Path, page_number: int, dpi: int = 200) -> np.ndarray | None:
    """Render a single PDF page to BGR numpy array for lossless visual-asset cropping."""
    with tempfile.TemporaryDirectory(prefix="medocr_vis_") as tmpdir:
        prefix = str(Path(tmpdir) / "pg")
        subprocess.run(
            [
                "pdftoppm", "-png", "-r", str(dpi),
                "-f", str(page_number), "-l", str(page_number),
                str(pdf_path), prefix,
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )
        pngs = sorted(Path(tmpdir).glob("pg-*.png"))
        if not pngs:
            return None
        return cv2.imread(str(pngs[0]))


class NativePDFExtractor(BaseExtractor):
    """Extracts embedded digital text, word bboxes, tables, charts, and medical scans from PDFs."""

    name = "native_pdf"
    version = f"pdfplumber-{pdfplumber.__version__}"

    def extract(
        self,
        file_path: Path,
        source_type: SourceType,
        *,
        confidence_threshold: float,
        critical_token_threshold: float,
    ) -> List[PageResult]:
        pages: List[PageResult] = []
        with pdfplumber.open(str(file_path)) as pdf:
            for idx, page in enumerate(pdf.pages, start=1):
                width = float(page.width or 1.0)
                height = float(page.height or 1.0)

                # Filter out rotated diagonal watermark characters (e.g. 'FAKE - DEMO') so they
                # never corrupt clinical numbers/units (e.g. '29' -> 'K29', 'mg/dL' -> 'mDg/dL')!
                def _is_normal_char(obj: dict) -> bool:
                    if obj.get("object_type") != "char":
                        return True
                    if not obj.get("upright", True):
                        return False
                    mat = obj.get("matrix")
                    # Reject rotated diagonal watermarks (e.g. 45-degree 'FAKE - DEMO' stamps)
                    if mat and len(mat) >= 4 and (abs(float(mat[1])) > 0.05 or abs(float(mat[2])) > 0.05):
                        return False
                    # Reject giant background watermark glyphs (>44pt)
                    if float(obj.get("size", 0.0)) > 44.0:
                        return False
                    return True

                clean_page = page.filter(_is_normal_char)

                raw_words = clean_page.extract_words(
                    keep_blank_chars=False,
                    use_text_flow=True,
                    extra_attrs=["size"],
                )
                lines_by_y: dict[int, list[dict]] = defaultdict(list)
                for w in raw_words:
                    text = _clean_pdf_text(w.get("text", "")).strip()
                    if not text:
                        continue
                    y_bucket = round(float(w["top"]) / 4.0)
                    lines_by_y[y_bucket].append(w)

                raw_tokens: List[Token] = []
                blocks: List[TextBlock] = []
                review_reasons: List[str] = []
                caption_candidates: List[Tuple[float, float, float, str]] = []

                for y_key in sorted(lines_by_y.keys()):
                    row_words = sorted(lines_by_y[y_key], key=lambda item: float(item["x0"]))
                    line_tokens: List[Token] = []
                    for pos, w in enumerate(row_words):
                        txt = _clean_pdf_text(w["text"]).strip()
                        bbox = BoundingBox(
                            x0=_clamp(float(w["x0"]) / width),
                            y0=_clamp(float(w["top"]) / height),
                            x1=_clamp(float(w["x1"]) / width),
                            y1=_clamp(float(w["bottom"]) / height),
                        )
                        is_crit, crit_cat, warn = classify_token_criticality(
                            txt, is_line_start=(pos == 0)
                        )
                        tok = Token(
                            text=txt,
                            bbox=bbox,
                            confidence=1.0,
                            is_critical=is_crit,
                            critical_category=crit_cat,
                            needs_human_review=bool(warn),
                        )
                        if warn:
                            review_reasons.append(warn)
                        line_tokens.append(tok)

                    bound_line, bind_warns = bind_compound_tokens(
                        line_tokens,
                        confidence_threshold=confidence_threshold,
                        critical_token_threshold=critical_token_threshold,
                    )
                    review_reasons.extend(bind_warns)
                    raw_tokens.extend(bound_line)

                    line_text = " ".join(item["text"].strip() for item in row_words if item.get("text"))
                    if line_text:
                        line_bbox = BoundingBox(
                            x0=_clamp(min(float(i["x0"]) for i in row_words) / width),
                            y0=_clamp(min(float(i["top"]) for i in row_words) / height),
                            x1=_clamp(max(float(i["x1"]) for i in row_words) / width),
                            y1=_clamp(max(float(i["bottom"]) for i in row_words) / height),
                        )
                        # Split side-by-side caption segments separated by large horizontal gaps (>5% page width)
                        seg_words: List[dict] = []
                        for rw in row_words:
                            if seg_words and (float(rw["x0"]) - float(seg_words[-1]["x1"])) > width * 0.045:
                                sx0 = _clamp(min(float(i["x0"]) for i in seg_words) / width)
                                sx1 = _clamp(max(float(i["x1"]) for i in seg_words) / width)
                                stxt = " ".join(_clean_pdf_text(i["text"]).strip() for i in seg_words)
                                caption_candidates.append(((line_bbox.y0 + line_bbox.y1) / 2.0, sx0, sx1, stxt))
                                seg_words = [rw]
                            else:
                                seg_words.append(rw)
                        if seg_words:
                            sx0 = _clamp(min(float(i["x0"]) for i in seg_words) / width)
                            sx1 = _clamp(max(float(i["x1"]) for i in seg_words) / width)
                            stxt = " ".join(_clean_pdf_text(i["text"]).strip() for i in seg_words)
                            caption_candidates.append(((line_bbox.y0 + line_bbox.y1) / 2.0, sx0, sx1, stxt))
                        block_flagged = any(t.needs_human_review for t in bound_line)
                        blocks.append(
                            TextBlock(
                                text=line_text,
                                bbox=line_bbox,
                                confidence=1.0,
                                block_type="line",
                                needs_human_review=block_flagged,
                            )
                        )

                extracted_tables: List[ExtractedTable] = []
                for raw_table in clean_page.extract_tables() or []:
                    cleaned_rows = [
                        [(cell or "").strip().replace("\n", " ") for cell in row]
                        for row in raw_table
                        if row and any((cell or "").strip() for cell in row)
                    ]
                    if cleaned_rows:
                        tbl, tbl_warns = parse_structured_lab_table(idx, cleaned_rows)
                        extracted_tables.append(tbl)
                        review_reasons.extend(tbl_warns)

                # Phase 1c: Extract & classify embedded visual assets (charts, graphs, X-ray/CT/MRI scans)
                visual_assets: List[VisualAsset] = []
                raw_images = [
                    im for im in (page.images or [])
                    if (float(im.get("x1", 0)) - float(im.get("x0", 0))) >= 80
                    and (float(im.get("bottom", 0)) - float(im.get("top", 0))) >= 80
                ]
                if raw_images:
                    page_bgr = _render_pdf_page_bgr(file_path, idx, dpi=150)
                    if page_bgr is not None:
                        img_h, img_w = page_bgr.shape[:2]
                        for img_i, im_meta in enumerate(raw_images, start=1):
                            nx0 = _clamp(float(im_meta.get("x0", 0.0)) / width)
                            ny0 = _clamp(float(im_meta.get("top", 0.0)) / height)
                            nx1 = _clamp(float(im_meta.get("x1", 0.0)) / width)
                            ny1 = _clamp(float(im_meta.get("bottom", 0.0)) / height)
                            px0, py0 = int(nx0 * img_w), int(ny0 * img_h)
                            px1, py1 = int(nx1 * img_w), int(ny1 * img_h)
                            if (px1 - px0) < 30 or (py1 - py0) < 30:
                                continue
                            crop = page_bgr[py0:py1, px0:px1]
                            cap = find_nearest_caption(caption_candidates, ny0, ny1, target_x0=nx0, target_x1=nx1)
                            asset = classify_and_analyze_visual(
                                crop,
                                asset_id=f"p{idx}_fig{img_i}",
                                page_number=idx,
                                bbox=BoundingBox(x0=nx0, y0=ny0, x1=nx1, y1=ny1),
                                caption=cap,
                                confidence_threshold=confidence_threshold,
                            )
                            visual_assets.append(asset)
                            if asset.asset_type == VisualAssetType.MEDICAL_IMAGING:
                                review_reasons.append(
                                    f"Embedded medical imaging ({asset.modality_hint}) detected "
                                    f"({asset.asset_id}): requires clinician visual review."
                                )
                            elif asset.needs_human_review:
                                review_reasons.append(
                                    f"Embedded visual ({asset.asset_type.value}, {asset.asset_id}) "
                                    f"flagged for verification (conf {asset.confidence:.0%})."
                                )

                if raw_images:
                    gc.collect()
                full_page_text = _clean_pdf_text((clean_page.extract_text(layout=False) or "").strip())
                if not full_page_text and blocks:
                    full_page_text = "\n".join(b.text for b in blocks)

                page_conf = 1.0 if full_page_text else 0.0
                if not full_page_text and not visual_assets:
                    review_reasons.append("Page contains no extractable text.")

                flagged_count = sum(1 for t in raw_tokens if t.needs_human_review)
                dedup_reasons = list(dict.fromkeys(review_reasons))

                pages.append(
                    PageResult(
                        page_number=idx,
                        width=width,
                        height=height,
                        text=full_page_text,
                        mean_word_confidence=page_conf,
                        confidence=page_conf,
                        content_coverage=1.0 if (full_page_text or visual_assets) else 0.0,
                        unread_regions=[],
                        flagged_tokens_count=flagged_count,
                        needs_human_review=bool(dedup_reasons) or page_conf < confidence_threshold,
                        review_reasons=dedup_reasons,
                        blocks=blocks,
                        tokens=raw_tokens,
                        tables=extracted_tables,
                        visual_assets=visual_assets,
                    )
                )
        return pages
