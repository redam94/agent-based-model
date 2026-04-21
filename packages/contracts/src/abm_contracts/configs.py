"""Config bundle metadata + response schemas."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from .ids import ConfigId


class StoredYamlFile(BaseModel):
    """One YAML file inside a config bundle."""

    filename: str = Field(pattern=r"^[A-Za-z0-9_\-]+\.yaml$")
    object_key: str
    size_bytes: int = Field(ge=0)


class ConfigInfo(BaseModel):
    """Config bundle record + the YAML files that make it up."""

    model_config = ConfigDict(extra="forbid")

    config_id: ConfigId
    fingerprint: str
    name: str | None = None
    created_at: datetime
    files: list[StoredYamlFile]


class ConfigSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    config_id: ConfigId
    name: str | None = None
    created_at: datetime
    n_files: int


__all__ = [
    "ConfigInfo",
    "ConfigSummary",
    "StoredYamlFile",
]
