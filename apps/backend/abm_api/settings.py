"""Backend runtime settings, sourced from environment variables."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Single source of truth for backend configuration.

    Values come from environment variables (12-factor). Defaults are
    oriented to local dev compose.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ---- Redis / arq ----
    redis_url: str = Field(default="redis://redis:6379/0", alias="REDIS_URL")

    # ---- Object store ----
    # When S3_ENDPOINT_URL is unset, fall back to a local filesystem store
    # rooted at ``local_store_root``. Dev/compose sets ``S3_ENDPOINT_URL`` so
    # this branch is a dev-without-minio convenience.
    s3_endpoint_url: str | None = Field(default=None, alias="S3_ENDPOINT_URL")
    s3_bucket: str = Field(default="abm", alias="S3_BUCKET")
    aws_region: str = Field(default="us-east-1", alias="AWS_DEFAULT_REGION")
    local_store_root: Path = Field(
        default=Path("/tmp/abm_object_store"),
        alias="ABM_LOCAL_STORE_ROOT",
    )

    # ---- Metadata DB ----
    metadata_db_path: Path = Field(
        # Default lives under /tmp so the container's non-root user can write.
        # Dev compose mounts a named volume here for persistence across restarts.
        default=Path("/tmp/abm_metadata.sqlite3"),
        alias="ABM_METADATA_DB",
    )

    # ---- Backend misc ----
    cors_allow_origins: list[str] = Field(default_factory=lambda: ["*"])
    # Resolved at startup; not a user-facing knob. None => compute at startup.
    code_version: str | None = Field(default=None, alias="ABM_CODE_VERSION")


def load_settings() -> Settings:
    """Small wrapper so other modules don't import Settings directly."""
    return Settings()


__all__ = ["Settings", "load_settings"]
