"""Run lifecycle schemas: submit, status, manifest, progress events."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .ids import ConfigId, DatasetId, RunId, ScenarioId

RunStatus = Literal["queued", "running", "completed", "failed", "cancelled"]


class RunSubmit(BaseModel):
    """POST /runs request body."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: DatasetId
    config_id: ConfigId
    seed: int = Field(ge=0)
    scenario_id: ScenarioId | None = None
    # Optional human-readable label; not part of the content-addressed hash.
    label: str | None = None


class RunManifest(BaseModel):
    """Immutable manifest written to S3 at run completion."""

    model_config = ConfigDict(extra="forbid")

    run_id: RunId
    dataset_id: DatasetId
    config_id: ConfigId
    scenario_id: ScenarioId | None = None
    seed: int
    code_version: str = Field(
        description="SHA of the packages/abm subtree the run used."
    )
    artifacts: dict[str, str] = Field(
        default_factory=dict,
        description="Logical name -> S3 object key (e.g., 'brand_sales' -> 'runs/.../brand_sales.parquet').",
    )
    dataset_fingerprint: str
    config_fingerprint: str
    kernel_variant: str = "default"


class RunInfo(BaseModel):
    """GET /runs/{id} response."""

    model_config = ConfigDict(extra="forbid")

    run_id: RunId
    dataset_id: DatasetId
    config_id: ConfigId
    scenario_id: ScenarioId | None = None
    seed: int
    status: RunStatus
    created_at: datetime
    completed_at: datetime | None = None
    error: str | None = None
    manifest: RunManifest | None = None


class RunSummary(BaseModel):
    """Lightweight row for GET /runs (list)."""

    model_config = ConfigDict(extra="forbid")

    run_id: RunId
    status: RunStatus
    dataset_id: DatasetId
    config_id: ConfigId
    created_at: datetime


class RunSubmitResponse(BaseModel):
    """202 response body for POST /runs."""

    model_config = ConfigDict(extra="forbid")

    run_id: RunId
    status: RunStatus                   # queued | completed (idempotent short-circuit)
    deduplicated: bool = Field(
        default=False,
        description="True when the same (dataset, config, scenario, seed) already ran.",
    )


class CancelResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: RunId
    cancel_requested: bool


# ---------------------------------------------------------------------------
# Progress events (SSE payloads)
# ---------------------------------------------------------------------------


class ProgressEvent(BaseModel):
    """Event pushed to ``progress:{run_id}`` by the worker and fanned out as SSE."""

    model_config = ConfigDict(extra="forbid")

    run_id: RunId
    phase: str
    iteration: int = Field(ge=0)
    total: int = Field(ge=0)
    loss: float | None = None
    eta_seconds: float | None = None


__all__ = [
    "CancelResponse",
    "ProgressEvent",
    "RunInfo",
    "RunManifest",
    "RunStatus",
    "RunSubmit",
    "RunSubmitResponse",
    "RunSummary",
]
