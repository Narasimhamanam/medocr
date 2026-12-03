"""Default engine registry wiring for Phase 1 digital extraction."""

from __future__ import annotations

from medocr.engines.base import BaseExtractor, EngineRegistry
from medocr.engines.docx_native import NativeDOCXExtractor
from medocr.engines.pdf_native import NativePDFExtractor
from medocr.engines.tesseract_ocr import TesseractOCREngine


def build_default_registry() -> EngineRegistry:
    registry = EngineRegistry()
    registry.register(NativePDFExtractor())
    registry.register(NativeDOCXExtractor())
    registry.register(TesseractOCREngine())
    return registry


__all__ = [
    "BaseExtractor",
    "EngineRegistry",
    "NativeDOCXExtractor",
    "NativePDFExtractor",
    "TesseractOCREngine",
    "build_default_registry",
]
