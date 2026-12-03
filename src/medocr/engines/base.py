"""Pluggable extraction/OCR engine interface, registry, and structured lab-table parser."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Tuple

from medocr.lexicon import check_genotype_plausibility
from medocr.schemas import BoundingBox, ExtractedTable, PageResult, SourceType, StructuredLabRow


def parse_structured_lab_table(
    page_number: int,
    raw_rows: List[List[str]],
    bbox: BoundingBox | None = None,
) -> Tuple[ExtractedTable, List[str]]:
    """
    Build an ExtractedTable with headers, raw rows, and typed StructuredLabRow entries
    when the table header matches a clinical lab/biomarker/result schema.
    Also runs clinical plausibility checks (e.g. APOE genotype format).
    """
    cleaned = [
        [c.strip().replace("\n", " ") for c in row]
        for row in raw_rows
        if row and any(c.strip() for c in row)
    ]
    if not cleaned:
        return ExtractedTable(page_number=page_number, bbox=bbox), []

    headers = cleaned[0]
    norm_headers = [h.lower().strip() for h in headers]

    def _find_col(keywords: Tuple[str, ...]) -> int | None:
        for idx, h in enumerate(norm_headers):
            if any(k in h for k in keywords):
                return idx
        return None

    col_test = _find_col(("test", "parameter", "analyte", "assessment", "biomarker"))
    col_res = _find_col(("result", "observed", "value", "score"))
    col_unit = _find_col(("unit",))
    col_range = _find_col(("reference", "range", "normal", "max"))
    col_flag = _find_col(("flag", "status", "interpretation"))

    structured: List[StructuredLabRow] = []
    warnings: List[str] = []

    if col_test is not None and col_res is not None:
        for row in cleaned[1:]:
            def _cell(idx: int | None) -> str:
                if idx is None or idx >= len(row):
                    return ""
                return row[idx].strip()

            test_val = _cell(col_test)
            res_val = _cell(col_res)
            if not test_val and not res_val:
                continue
            structured.append(
                StructuredLabRow(
                    test=test_val,
                    result=res_val,
                    unit=_cell(col_unit),
                    reference_range=_cell(col_range),
                    flag=_cell(col_flag),
                )
            )
            geno_warn = check_genotype_plausibility(test_val, res_val)
            if geno_warn:
                warnings.append(geno_warn)

    return (
        ExtractedTable(
            page_number=page_number,
            bbox=bbox,
            headers=headers,
            rows=cleaned,
            structured_rows=structured,
        ),
        warnings,
    )


class BaseExtractor(ABC):
    """Common contract for all native extractors and OCR engines."""

    name: str = "base"
    version: str = "0.0.0"

    @abstractmethod
    def extract(
        self,
        file_path: Path,
        source_type: SourceType,
        *,
        confidence_threshold: float,
        critical_token_threshold: float,
    ) -> List[PageResult]:
        """Extract text, bounding boxes, structured tables, coverage, and confidence per page."""


class EngineRegistry:
    """Registry allowing engines to be swapped, compared, or ensembled."""

    def __init__(self) -> None:
        self._engines: Dict[str, BaseExtractor] = {}

    def register(self, engine: BaseExtractor) -> None:
        self._engines[engine.name] = engine

    def get(self, name: str) -> BaseExtractor:
        if name not in self._engines:
            raise KeyError(f"Extraction engine '{name}' is not registered.")
        return self._engines[name]

    def list_engines(self) -> Dict[str, str]:
        return {name: eng.version for name, eng in self._engines.items()}
