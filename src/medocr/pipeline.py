"""Core extraction pipeline connecting input router, pluggable engines, coverage & required-field checks."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import List, Optional, Tuple

from medocr.config import get_settings
from medocr.coverage import check_required_lab_fields
from medocr.engines import EngineRegistry, build_default_registry
from medocr.overlay import render_page_overlay_b64
from medocr.router import detect_mime_from_bytes, route_document
from medocr.schemas import DocumentResult, ProcessingMetadata, VisualAssetType
from medocr.security import ephemeral_file, sanitize_filename
from medocr.visuals import _detect_modality_from_text

_REGISTRY: Optional[EngineRegistry] = None


def get_registry() -> EngineRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = build_default_registry()
    return _REGISTRY


def extract_document_bytes(
    data: bytes,
    filename: str,
    *,
    registry: Optional[EngineRegistry] = None,
    include_overlays: bool = False,
    engine_override: Optional[str] = None,
) -> Tuple[DocumentResult, List[Optional[str]]]:
    """Run full Phase 1 extraction on raw file bytes with guaranteed temp-file cleanup."""
    settings = get_settings()
    reg = registry or get_registry()

    if settings.max_upload_mb > 0:
        max_bytes = settings.max_upload_mb * 1024 * 1024
        if len(data) > max_bytes:
            raise ValueError(
                f"File exceeds configured maximum upload size of {settings.max_upload_mb} MB."
            )

    _, ext = detect_mime_from_bytes(data)
    safe_name = sanitize_filename(filename)
    doc_id = str(uuid.uuid4())
    started = time.perf_counter()

    with ephemeral_file(data, suffix=ext) as temp_path:
        decision = route_document(temp_path, data)
        selected_engine = engine_override if (engine_override and engine_override != 'auto') else decision.engine_name
        engine = reg.get(selected_engine)
        pages = engine.extract(
            temp_path,
            decision.source_type,
            confidence_threshold=settings.confidence_threshold,
            critical_token_threshold=settings.critical_token_threshold,
        )

        overlays: List[Optional[str]] = []
        if include_overlays:
            for p in pages[: settings.max_overlay_pages]:
                try:
                    overlays.append(
                        render_page_overlay_b64(
                            temp_path, decision.source_type, p, total_pages=len(pages)
                        )
                    )
                except Exception:
                    overlays.append(None)

    duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
    full_text = "\n\n".join(p.text for p in pages if p.text).strip()

    all_tokens = [t for p in pages for t in p.tokens]
    all_tables = [tb for p in pages for tb in p.tables]
    all_visuals = [va for p in pages for va in p.visual_assets]
    fname_modality = _detect_modality_from_text(safe_name.replace("_", " ").replace("-", " "))
    for va in all_visuals:
        if va.asset_type == VisualAssetType.MEDICAL_IMAGING and va.modality_hint == "unknown" and fname_modality != "unknown":
            va.modality_hint = fname_modality
    charts_count = sum(1 for va in all_visuals if va.asset_type == VisualAssetType.CHART_OR_GRAPH)
    med_img_count = sum(1 for va in all_visuals if va.asset_type == VisualAssetType.MEDICAL_IMAGING)
    crit_tokens = [t for t in all_tokens if t.is_critical]
    crit_flagged = [t for t in crit_tokens if t.needs_human_review]
    flagged_total = sum(1 for t in all_tokens if t.needs_human_review)
    unread_total = sum(len(p.unread_regions) for p in pages)

    if pages:
        mean_word_conf = round(
            sum(p.mean_word_confidence for p in pages) / len(pages), 4
        )
        content_coverage = round(
            sum(p.content_coverage for p in pages) / len(pages), 4
        )
    else:
        mean_word_conf = 0.0
        content_coverage = 0.0

    review_reasons: List[str] = []
    for p in pages:
        for r in p.review_reasons:
            review_reasons.append(f"Page {p.page_number}: {r}")

    # P0-1: Required-field completeness check for lab/biomarker reports
    missing_req = check_required_lab_fields(full_text, all_tables)
    if missing_req:
        review_reasons.append(
            f"Lab report missing required field(s): {', '.join(missing_req)}."
        )

    needs_review = (
        bool(review_reasons)
        or mean_word_conf < settings.confidence_threshold
        or content_coverage < 0.90
        or unread_total > 0
        or flagged_total > 0
        or bool(missing_req)
    )

    result = DocumentResult(
        document_id=doc_id,
        filename=safe_name,
        source_type=decision.source_type,
        mime_type=decision.mime_type,
        engine_used=engine.name,
        engine_version=engine.version,
        full_text=full_text,
        mean_word_confidence=mean_word_conf,
        overall_confidence=mean_word_conf,
        content_coverage=content_coverage,
        unread_regions_total=unread_total,
        missing_required_fields=missing_req,
        visual_assets_total=len(all_visuals),
        charts_count=charts_count,
        medical_images_count=med_img_count,
        needs_human_review=needs_review,
        review_reasons=review_reasons,
        critical_tokens_total=len(crit_tokens),
        critical_tokens_flagged=len(crit_flagged),
        flagged_tokens_total=flagged_total,
        pages=pages,
        processing_metadata=ProcessingMetadata(
            duration_ms=duration_ms,
            page_count=len(pages),
            confidence_threshold=settings.confidence_threshold,
            critical_token_threshold=settings.critical_token_threshold,
            routing_reason=decision.reason,
            preprocessing_steps=list(getattr(engine, 'last_preprocessing_steps', [])),
        ),
    )
    return result, overlays


def extract_document_path(
    file_path: Path,
    *,
    registry: Optional[EngineRegistry] = None,
) -> DocumentResult:
    """Convenience wrapper for local evaluation scripts."""
    data = file_path.read_bytes()
    result, _ = extract_document_bytes(data, file_path.name, registry=registry)
    return result
