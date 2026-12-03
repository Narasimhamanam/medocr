"""Native DOCX extractor preserving reading order across headers, paragraphs, tables, footers, and embedded visuals."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, List, Tuple

import cv2
import docx
import numpy as np
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from medocr.engines.base import BaseExtractor, parse_structured_lab_table
from medocr.lexicon import bind_compound_tokens, classify_token_criticality
from medocr.schemas import (
    ExtractedTable,
    PageResult,
    SourceType,
    TextBlock,
    Token,
    VisualAsset,
    VisualAssetType,
)
from medocr.visuals import classify_and_analyze_visual

BLIP_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}blip"
EMBED_ATTR = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"


def _iter_body_items(doc: DocxDocument) -> Iterator[Tuple[str, Paragraph | Table]]:
    """Yield paragraphs and tables in exact XML document order."""
    body = doc.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield "paragraph", Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield "table", Table(child, doc)


class NativeDOCXExtractor(BaseExtractor):
    """Extracts structured text, tables, charts, and medical scans directly from DOCX XML."""

    name = "native_docx"
    version = f"python-docx-{docx.__version__}"

    def extract(
        self,
        file_path: Path,
        source_type: SourceType,
        *,
        confidence_threshold: float,
        critical_token_threshold: float,
    ) -> List[PageResult]:
        doc = docx.Document(str(file_path))
        blocks: List[TextBlock] = []
        tokens: List[Token] = []
        tables: List[ExtractedTable] = []
        visual_assets: List[VisualAsset] = []
        lines: List[str] = []
        review_reasons: List[str] = []

        def _process_line(text: str, block_type: str) -> None:
            raw_line_tokens: List[Token] = []
            for pos, word in enumerate(text.split()):
                is_crit, crit_cat, warn = classify_token_criticality(
                    word, is_line_start=(pos == 0)
                )
                if warn:
                    review_reasons.append(warn)
                raw_line_tokens.append(
                    Token(
                        text=word,
                        bbox=None,
                        confidence=1.0,
                        is_critical=is_crit,
                        critical_category=crit_cat,
                        needs_human_review=bool(warn),
                    )
                )
            bound, warns = bind_compound_tokens(
                raw_line_tokens,
                confidence_threshold=confidence_threshold,
                critical_token_threshold=critical_token_threshold,
            )
            review_reasons.extend(warns)
            tokens.extend(bound)
            blocks.append(
                TextBlock(
                    text=text,
                    confidence=1.0,
                    block_type=block_type,
                    needs_human_review=any(t.needs_human_review for t in bound),
                )
            )
            lines.append(text)

        seen_headers: set[str] = set()
        for section in doc.sections:
            for p in section.header.paragraphs:
                txt = p.text.strip()
                if txt and txt not in seen_headers:
                    seen_headers.add(txt)
                    _process_line(txt, "header")

        body_items = list(_iter_body_items(doc))
        fig_counter = 0

        for idx_item, (kind, item) in enumerate(body_items):
            if kind == "paragraph" and isinstance(item, Paragraph):
                txt = item.text.strip()
                if txt:
                    _process_line(txt, "paragraph")

                # Phase 1c: Detect embedded images (charts, X-rays, CT/US scans) inside paragraph XML
                blips = item._p.findall(f".//{BLIP_NS}")
                for blip in blips:
                    r_id = blip.get(EMBED_ATTR)
                    if not r_id or r_id not in doc.part.related_parts:
                        continue
                    img_part = doc.part.related_parts[r_id]
                    raw_bytes = getattr(img_part, "blob", None)
                    if not raw_bytes:
                        continue
                    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img_bgr is None:
                        continue

                    # Look for caption in current, next, or previous paragraph
                    caption = txt or None
                    if not caption and idx_item + 1 < len(body_items):
                        nk, ni = body_items[idx_item + 1]
                        if nk == "paragraph" and isinstance(ni, Paragraph) and ni.text.strip():
                            caption = ni.text.strip()
                    if not caption and idx_item - 1 >= 0:
                        pk, pi = body_items[idx_item - 1]
                        if pk == "paragraph" and isinstance(pi, Paragraph) and pi.text.strip():
                            caption = pi.text.strip()

                    fig_counter += 1
                    asset = classify_and_analyze_visual(
                        img_bgr,
                        asset_id=f"docx_fig{fig_counter}",
                        page_number=1,
                        bbox=None,
                        caption=caption,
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

            elif kind == "table" and isinstance(item, Table):
                rows_data: List[List[str]] = []
                for row in item.rows:
                    row_cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                    if any(row_cells):
                        rows_data.append(row_cells)
                        _process_line(" | ".join(c for c in row_cells if c), "table_cell")
                if rows_data:
                    tbl, tbl_warns = parse_structured_lab_table(1, rows_data)
                    tables.append(tbl)
                    review_reasons.extend(tbl_warns)

        seen_footers: set[str] = set()
        for section in doc.sections:
            for p in section.footer.paragraphs:
                txt = p.text.strip()
                if txt and txt not in seen_footers:
                    seen_footers.add(txt)
                    _process_line(txt, "footer")

        full_text = "\n".join(lines).strip()
        page_conf = 1.0 if full_text else 0.0
        if not full_text and not visual_assets:
            review_reasons.append("DOCX contains no extractable text.")

        dedup_reasons = list(dict.fromkeys(review_reasons))
        flagged_count = sum(1 for t in tokens if t.needs_human_review)

        return [
            PageResult(
                page_number=1,
                width=0.0,
                height=0.0,
                text=full_text,
                mean_word_confidence=page_conf,
                confidence=page_conf,
                content_coverage=1.0 if (full_text or visual_assets) else 0.0,
                unread_regions=[],
                flagged_tokens_count=flagged_count,
                needs_human_review=bool(dedup_reasons) or page_conf < confidence_threshold,
                review_reasons=dedup_reasons,
                blocks=blocks,
                tokens=tokens,
                tables=tables,
                visual_assets=visual_assets,
            )
        ]
