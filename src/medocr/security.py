"""API-key authentication, audit logging, and ephemeral PHI-safe file handling."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import secrets
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from fastapi import Header, HTTPException, status

from medocr.config import get_settings

logger = logging.getLogger("medocr.audit")

SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(filename: Optional[str]) -> str:
    """Strip directory traversal and unsafe characters from uploaded filenames."""
    if not filename:
        return "document"
    base = Path(filename).name
    cleaned = SAFE_FILENAME_RE.sub("_", base).strip("._")
    return cleaned or "document"


def hash_api_key(api_key: Optional[str]) -> str:
    """Return a non-reversible short hash of an API key for audit logs."""
    if not api_key:
        return "anonymous"
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]


def verify_api_key(x_api_key: Optional[str] = Header(default=None)) -> str:
    """FastAPI dependency enforcing X-API-Key authentication when enabled."""
    settings = get_settings()
    if not settings.require_api_key:
        return "auth-disabled"
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header.",
        )
    for valid in settings.valid_api_keys:
        if secrets.compare_digest(x_api_key, valid):
            return hash_api_key(x_api_key)
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Invalid API key.",
    )


def log_audit_event(
    *,
    request_id: str,
    actor_hash: str,
    action: str,
    outcome: str,
    source_type: Optional[str] = None,
    page_count: Optional[int] = None,
    duration_ms: Optional[float] = None,
) -> None:
    """Write a non-PHI audit record (never includes document content or filenames)."""
    logger.info(
        "audit_event",
        extra={
            "audit": {
                "request_id": request_id,
                "actor_hash": actor_hash,
                "action": action,
                "outcome": outcome,
                "source_type": source_type,
                "page_count": page_count,
                "duration_ms": round(duration_ms, 2) if duration_ms is not None else None,
            }
        },
    )


@contextmanager
def ephemeral_file(data: bytes, suffix: str = "") -> Iterator[Path]:
    """Write bytes to a restricted temp file and guarantee deletion on exit."""
    fd, raw_path = tempfile.mkstemp(prefix="medocr_", suffix=suffix)
    path = Path(raw_path)
    try:
        os.chmod(path, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        yield path
    finally:
        try:
            if path.exists():
                path.unlink()
        except OSError:
            logger.warning("ephemeral_cleanup_failed")
