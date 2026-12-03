"""Thread-safe observability metrics (non-PHI counters and latency aggregates)."""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Dict


class MetricsStore:
    """In-memory metrics collector exposed via /metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests_total: Dict[str, int] = defaultdict(int)
        self.documents_by_source: Dict[str, int] = defaultdict(int)
        self.review_flagged_total: int = 0
        self.errors_total: int = 0
        self.latency_ms_sum: float = 0.0
        self.latency_count: int = 0

    def record_extraction(
        self,
        *,
        source_type: str,
        duration_ms: float,
        needs_human_review: bool,
        endpoint: str = "extract",
    ) -> None:
        with self._lock:
            self.requests_total[endpoint] += 1
            self.documents_by_source[source_type] += 1
            if needs_human_review:
                self.review_flagged_total += 1
            self.latency_ms_sum += duration_ms
            self.latency_count += 1

    def record_error(self, endpoint: str = "extract") -> None:
        with self._lock:
            self.requests_total[endpoint] += 1
            self.errors_total += 1

    def snapshot(self) -> Dict[str, object]:
        with self._lock:
            avg_ms = (
                round(self.latency_ms_sum / self.latency_count, 2)
                if self.latency_count
                else 0.0
            )
            return {
                "requests_total": dict(self.requests_total),
                "documents_by_source": dict(self.documents_by_source),
                "review_flagged_total": self.review_flagged_total,
                "errors_total": self.errors_total,
                "avg_extraction_latency_ms": avg_ms,
                "extractions_completed": self.latency_count,
            }


metrics_store = MetricsStore()
