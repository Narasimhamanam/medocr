"""Versioned /v1 Pydantic output schemas for MedOCR (with Phase 1c Visual Assets)."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from medocr import SCHEMA_VERSION

ASSISTIVE_NOTICE = (
    "OCR and text-extraction output is assistive only and must be verified "
    "by a qualified human before clinical or operational use."
)


def dump_model(model: BaseModel) -> Dict[str, Any]:
    """Serialize Pydantic model cleanly across Pydantic v2 and v1."""
    if hasattr(model, "model_dump"):
        return model.model_dump(mode="json")  # type: ignore[no-any-return]
    return model.dict()  # type: ignore[no-any-return]


class SourceType(str, Enum):
    DIGITAL_PDF = "digital_pdf"
    SCANNED_PDF = "scanned_pdf"
    IMAGE_PDF = "image_pdf"
    DOCX = "docx"
    IMAGE = "image"
    SCANNED_IMAGE = "scanned_image"


class VisualAssetType(str, Enum):
    CHART_OR_GRAPH = "chart_or_graph"
    MEDICAL_IMAGING = "medical_imaging"
    LOGO_OR_SIGNATURE = "logo_or_signature"
    OTHER_FIGURE = "other_figure"


class JobState(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class BoundingBox(BaseModel):
    """Normalized [0.0, 1.0] coordinates relative to page width and height."""

    x0: float = Field(..., ge=0.0, le=1.0)
    y0: float = Field(..., ge=0.0, le=1.0)
    x1: float = Field(..., ge=0.0, le=1.0)
    y1: float = Field(..., ge=0.0, le=1.0)


class Token(BaseModel):
    """Single extracted word/compound clinical token with confidence and review flag."""

    text: str
    bbox: Optional[BoundingBox] = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    is_critical: bool = False
    critical_category: Optional[str] = None
    needs_human_review: bool = False


class TextBlock(BaseModel):
    """Logical line, cell, or paragraph block (propagates any flagged child token)."""

    text: str
    bbox: Optional[BoundingBox] = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    block_type: str = "line"
    needs_human_review: bool = False


class StructuredLabRow(BaseModel):
    """Normalized clinical lab result row."""

    test: str
    result: str = ""
    unit: str = ""
    reference_range: str = ""
    flag: str = ""


class ExtractedTable(BaseModel):
    """Structured table extracted from digital PDF, DOCX, or raster image."""

    page_number: int = Field(..., ge=1)
    bbox: Optional[BoundingBox] = None
    headers: List[str] = Field(default_factory=list)
    rows: List[List[str]] = Field(default_factory=list)
    structured_rows: List[StructuredLabRow] = Field(default_factory=list)


class VisualAsset(BaseModel):
    """Embedded non-text visual asset (chart, graph, X-ray/CT/MRI/US scan, or logo)."""

    asset_id: str
    page_number: int = Field(..., ge=1)
    asset_type: VisualAssetType
    modality_hint: str = "unknown"  # xray, ct, mri, ultrasound, ecg, chart, logo, unknown
    bbox: Optional[BoundingBox] = None
    width_px: int = 0
    height_px: int = 0
    caption: Optional[str] = None
    extracted_text: str = ""
    chart_data_points: List[str] = Field(default_factory=list)
    burned_in_markers: List[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    requires_clinician_visual_review: bool = False
    needs_human_review: bool = False
    safety_notice: Optional[str] = None
    image_png_b64: Optional[str] = None


class PageResult(BaseModel):
    """Extraction output for a single page or logical split page."""

    page_number: int = Field(..., ge=1)
    width: float = Field(default=0.0, ge=0.0)
    height: float = Field(default=0.0, ge=0.0)
    text: str = ""
    mean_word_confidence: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    content_coverage: float = Field(default=1.0, ge=0.0, le=1.0)
    unread_regions: List[BoundingBox] = Field(default_factory=list)
    flagged_tokens_count: int = 0
    needs_human_review: bool = False
    review_reasons: List[str] = Field(default_factory=list)
    blocks: List[TextBlock] = Field(default_factory=list)
    tokens: List[Token] = Field(default_factory=list)
    tables: List[ExtractedTable] = Field(default_factory=list)
    visual_assets: List[VisualAsset] = Field(default_factory=list)


class ProcessingMetadata(BaseModel):
    """Non-PHI operational metadata for observability and auditing."""

    duration_ms: float = Field(..., ge=0.0)
    page_count: int = Field(..., ge=0)
    confidence_threshold: float
    critical_token_threshold: float
    processed_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    routing_reason: str = ""
    preprocessing_steps: List[str] = Field(default_factory=list)
    assistive_notice: str = ASSISTIVE_NOTICE


class DocumentResult(BaseModel):
    """Stable /v1 extraction response schema."""

    schema_version: str = SCHEMA_VERSION
    document_id: str
    filename: str
    source_type: SourceType
    mime_type: str
    engine_used: str
    engine_version: str
    full_text: str
    mean_word_confidence: float = Field(..., ge=0.0, le=1.0)
    overall_confidence: float = Field(..., ge=0.0, le=1.0)
    content_coverage: float = Field(default=1.0, ge=0.0, le=1.0)
    unread_regions_total: int = 0
    missing_required_fields: List[str] = Field(default_factory=list)
    visual_assets_total: int = 0
    charts_count: int = 0
    medical_images_count: int = 0
    needs_human_review: bool = False
    review_reasons: List[str] = Field(default_factory=list)
    critical_tokens_total: int = 0
    critical_tokens_flagged: int = 0
    flagged_tokens_total: int = 0
    pages: List[PageResult] = Field(default_factory=list)
    processing_metadata: ProcessingMetadata


class JobSubmissionResponse(BaseModel):
    """Response returned when an async extraction job is queued."""

    schema_version: str = SCHEMA_VERSION
    job_id: str
    status: JobState
    submitted_at: str
    expires_in_seconds: int


class JobStatusResponse(BaseModel):
    """Status and optional completed result for an async job."""

    schema_version: str = SCHEMA_VERSION
    job_id: str
    status: JobState
    submitted_at: str
    completed_at: Optional[str] = None
    error: Optional[str] = None
    result: Optional[DocumentResult] = None


class CriticalTokenDetail(BaseModel):
    """Comparison outcome for a single ground-truth critical medical token."""

    token: str
    category: str
    matched: bool


class EvaluationReport(BaseModel):
    """Accuracy metrics comparing extracted text against ground truth."""

    cer: float = Field(..., ge=0.0)
    wer: float = Field(..., ge=0.0)
    char_accuracy: float = Field(..., ge=0.0, le=1.0)
    word_accuracy: float = Field(..., ge=0.0, le=1.0)
    critical_tokens_total: int = 0
    critical_tokens_matched: int = 0
    critical_token_recall: float = Field(..., ge=0.0, le=1.0)
    critical_token_precision: float = Field(..., ge=0.0, le=1.0)
    critical_token_accuracy: float = Field(..., ge=0.0, le=1.0)
    rows_expected: int = 0
    rows_recovered: int = 0
    row_recall: float = Field(default=1.0, ge=0.0, le=1.0)
    silent_omissions: int = 0
    missed_critical_tokens: List[CriticalTokenDetail] = Field(default_factory=list)
    passes_95_gate: bool = False
