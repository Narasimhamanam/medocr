"""Typed environment configuration for MedOCR (Pydantic v2 with v1 fallback)."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import List

from pydantic import Field

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict

    _PYDANTIC_V2_SETTINGS = True
except ImportError:
    from pydantic import BaseSettings  # type: ignore[no-redef]

    _PYDANTIC_V2_SETTINGS = False


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables (MEDOCR_*)."""

    env: str = Field(default="development")
    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8000)
    log_level: str = Field(default="INFO")

    # Access control
    api_keys: str = Field(default="dev-local-key-change-me")
    require_api_key: bool = Field(default=True)

    # Privacy & retention
    job_retention_seconds: int = Field(default=300, ge=30)
    max_upload_mb: int = Field(default=0, ge=0)  # 0 = no artificial cap

    # Routing & confidence
    pdf_min_chars_per_page: int = Field(default=25, ge=1)
    confidence_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    critical_token_threshold: float = Field(default=0.92, ge=0.0, le=1.0)
    sync_max_pages: int = Field(default=5, ge=1)
    max_overlay_pages: int = Field(default=3, ge=1)

    # CPU worker pool & self-hosted OCR
    max_workers: int = Field(default=2, ge=1, le=8)
    tesseract_cmd: str = Field(default="tesseract")
    tesseract_lang: str = Field(default="eng")

    if _PYDANTIC_V2_SETTINGS:
        model_config = SettingsConfigDict(
            env_prefix="MEDOCR_",
            env_file=".env",
            extra="ignore",
        )
    else:

        class Config:
            env_prefix = "MEDOCR_"
            env_file = ".env"
            extra = "ignore"

    @property
    def valid_api_keys(self) -> List[str]:
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    # Support dynamic env overrides in tests when cache is cleared.
    return Settings()


def reload_settings() -> Settings:
    """Clear cache and reload settings from current environment."""
    get_settings.cache_clear()
    _ = os.environ
    return get_settings()
