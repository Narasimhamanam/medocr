"""Structured JSON logging with strict PHI redaction (never logs document content)."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any, Dict

FORBIDDEN_LOG_FIELDS = frozenset(
    {
        "full_text",
        "text",
        "raw_text",
        "document_text",
        "content",
        "ground_truth",
        "tokens",
        "blocks",
        "patient_name",
        "phi",
    }
)


class PHIRedactionFilter(logging.Filter):
    """Block or scrub any accidental PHI fields attached to log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        for key in list(record.__dict__.keys()):
            if key.lower() in FORBIDDEN_LOG_FIELDS:
                setattr(record, key, "[REDACTED_PHI]")
        return True


class JSONFormatter(logging.Formatter):
    """Emit structured single-line JSON logs without document content."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_meta = getattr(record, "audit", None)
        if isinstance(extra_meta, dict):
            safe_meta = {
                k: ("[REDACTED_PHI]" if k.lower() in FORBIDDEN_LOG_FIELDS else v)
                for k, v in extra_meta.items()
            }
            payload["audit"] = safe_meta
        if record.exc_info:
            payload["error_type"] = record.exc_info[0].__name__ if record.exc_info[0] else "Exception"
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure root medocr logger with JSON formatting and PHI redaction."""
    logger = logging.getLogger("medocr")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JSONFormatter())
        handler.addFilter(PHIRedactionFilter())
        logger.addHandler(handler)
    logger.propagate = False
    return logger
