"""Lightweight in-process async job manager with automatic PHI TTL purging."""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Dict, Optional

from medocr.config import get_settings
from medocr.schemas import DocumentResult, JobState, JobStatusResponse


@dataclass
class _JobRecord:
    job_id: str
    status: JobState
    submitted_at: str
    created_monotonic: float
    completed_at: Optional[str] = None
    result: Optional[DocumentResult] = None
    error: Optional[str] = None


class EphemeralJobManager:
    """Thread-pool async job runner with automatic retention expiration."""

    def __init__(self, max_workers: int = 2) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, _JobRecord] = {}
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="medocr-worker")

    def purge_expired(self) -> int:
        """Delete jobs older than configured retention TTL to minimize PHI exposure."""
        ttl = get_settings().job_retention_seconds
        now = time.monotonic()
        removed = 0
        with self._lock:
            expired_ids = [
                jid for jid, rec in self._jobs.items() if (now - rec.created_monotonic) > ttl
            ]
            for jid in expired_ids:
                del self._jobs[jid]
                removed += 1
        return removed

    def submit(self, task_fn: Callable[[], DocumentResult]) -> _JobRecord:
        self.purge_expired()
        job_id = str(uuid.uuid4())
        rec = _JobRecord(
            job_id=job_id,
            status=JobState.QUEUED,
            submitted_at=datetime.now(timezone.utc).isoformat(),
            created_monotonic=time.monotonic(),
        )
        with self._lock:
            self._jobs[job_id] = rec

        def _runner() -> None:
            with self._lock:
                rec.status = JobState.PROCESSING
            try:
                res = task_fn()
                with self._lock:
                    rec.result = res
                    rec.status = JobState.COMPLETED
                    rec.completed_at = datetime.now(timezone.utc).isoformat()
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    rec.error = f"{exc.__class__.__name__}: {exc}"
                    rec.status = JobState.FAILED
                    rec.completed_at = datetime.now(timezone.utc).isoformat()

        self._executor.submit(_runner)
        return rec

    def get(self, job_id: str) -> Optional[JobStatusResponse]:
        self.purge_expired()
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            return JobStatusResponse(
                job_id=rec.job_id,
                status=rec.status,
                submitted_at=rec.submitted_at,
                completed_at=rec.completed_at,
                error=rec.error,
                result=rec.result,
            )
