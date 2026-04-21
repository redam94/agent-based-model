"""Dataset metadata + response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .ids import DatasetId

FrameKind = Literal[
    "spend",
    "price",
    "macro",
    "agents",
    "agent_channel_prefs",
    "agent_brand_affinity",
    "agent_price_sensitivity",
    "agent_brand_access",
    "creative_flighting",
    "brand_sales_target",
    "brand_share_target",
    "funnel_target",
    "switching_target",
]


class StoredFrame(BaseModel):
    """One parquet file stored under the dataset prefix."""

    kind: FrameKind
    object_key: str = Field(description="S3 key (e.g., datasets/<id>/spend.parquet).")
    size_bytes: int = Field(ge=0)
    n_rows: int = Field(ge=0)


class DatasetInfo(BaseModel):
    """Dataset record + manifest of its frames."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: DatasetId
    fingerprint: str          # same value as dataset_id; kept for forward-compat
    name: str | None = None
    created_at: datetime
    frames: list[StoredFrame]


class DatasetSummary(BaseModel):
    """Lightweight summary for list endpoints."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: DatasetId
    name: str | None = None
    created_at: datetime
    n_frames: int


__all__ = [
    "DatasetInfo",
    "DatasetSummary",
    "FrameKind",
    "StoredFrame",
]
