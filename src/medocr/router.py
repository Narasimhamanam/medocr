"""Phase 1 input-type detector and extraction router (magic bytes + per-page PDF text-layer check)."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import pdfplumber

from medocr.config import get_settings
from medocr.schemas import SourceType

PDF_MAGIC = b"%PDF-"
ZIP_MAGIC = b"PK\x03\x04"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"


class UnsupportedMediaError(ValueError):
    """Raised when uploaded bytes do not match any supported Phase 1 digital format."""


@dataclass(frozen=True)
class RoutingDecision:
    source_type: SourceType
    mime_type: str
    engine_name: str
    page_count_estimate: int
    reason: str


def detect_mime_from_bytes(data: bytes) -> Tuple[str, str]:
    """Identify file format from magic bytes rather than trusting file extensions."""
    if not data:
        raise UnsupportedMediaError("Uploaded file is empty.")
    if data.startswith(PDF_MAGIC):
        return "application/pdf", ".pdf"
    if data.startswith(PNG_MAGIC):
        return "image/png", ".png"
    if data.startswith(JPEG_MAGIC):
        return "image/jpeg", ".jpg"
    if data.startswith(ZIP_MAGIC):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                names = set(zf.namelist())
                if "word/document.xml" in names:
                    return (
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        ".docx",
                    )
        except zipfile.BadZipFile as exc:
            raise UnsupportedMediaError("Corrupted ZIP/DOCX archive.") from exc
    raise UnsupportedMediaError(
        "Unsupported file format for Phase 1. Supported: digital PDF, DOCX, PNG, JPG/JPEG."
    )


def inspect_pdf_text_layer(pdf_path: Path, min_chars_per_page: int) -> Tuple[bool, int, float, int]:
    """Check embedded digital text layer on EVERY page (catches image-only & hybrid PDFs)."""
    with pdfplumber.open(str(pdf_path)) as pdf:
        page_count = len(pdf.pages)
        if page_count == 0:
            raise UnsupportedMediaError("PDF contains zero pages.")
        char_counts = []
        textless_pages = 0
        for page in pdf.pages:
            txt = (page.extract_text() or "").strip()
            n_chars = len(txt)
            char_counts.append(n_chars)
            if n_chars < min_chars_per_page:
                textless_pages += 1
        avg_chars = sum(char_counts) / page_count
        has_full_text = textless_pages == 0 and avg_chars >= min_chars_per_page
        return has_full_text, page_count, avg_chars, textless_pages


def route_document(file_path: Path, data: bytes) -> RoutingDecision:
    """Route an uploaded Phase 1 document to native extraction or self-hosted OCR."""
    settings = get_settings()
    mime_type, _ = detect_mime_from_bytes(data)

    if mime_type == "application/pdf":
        has_text, page_count, avg_chars, textless_pages = inspect_pdf_text_layer(
            file_path, settings.pdf_min_chars_per_page
        )
        if has_text:
            return RoutingDecision(
                source_type=SourceType.DIGITAL_PDF,
                mime_type=mime_type,
                engine_name="native_pdf",
                page_count_estimate=page_count,
                reason=f"Embedded PDF text layer detected on all {page_count} page(s) ({avg_chars:.1f} chars/page) -> native_pdf.",
            )
        return RoutingDecision(
            source_type=SourceType.IMAGE_PDF,
            mime_type=mime_type,
            engine_name="tesseract_ocr",
            page_count_estimate=page_count,
            reason=(
                f"{textless_pages}/{page_count} PDF page(s) lack an embedded text layer "
                f"({avg_chars:.1f} avg chars/page) -> tesseract_ocr."
            ),
        )

    if mime_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return RoutingDecision(
            source_type=SourceType.DOCX,
            mime_type=mime_type,
            engine_name="native_docx",
            page_count_estimate=1,
            reason="Native DOCX XML package detected -> native_docx.",
        )

    return RoutingDecision(
        source_type=SourceType.IMAGE,
        mime_type=mime_type,
        engine_name="tesseract_ocr",
        page_count_estimate=1,
        reason=f"Digital image ({mime_type}) detected -> tesseract_ocr (with standalone medical scan gate).",
    )
