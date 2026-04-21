"""Contracts for ``/optimizations`` endpoints.

Optimization status mirrors run status: queued/running/completed/failed/
cancelled. Submit is idempotent on ``optimization_id``; callers supply a
slug (scenarios/optimizations have caller-chosen IDs, not content hashes --
the same request with a new ID is a legitimate re-run).
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .ids import ConfigId, DatasetId, OptimizationId

OptimizationStatus = Literal["queued", "running", "completed", "failed", "cancelled"]
OptimizationMode = Literal["best_mean", "robust_minimax"]


class OptimizationSubmit(BaseModel):
    """POST /optimizations request body."""

    model_config = ConfigDict(extra="forbid")

    optimization_id: OptimizationId
    """Caller-supplied slug. Re-using an ID overwrites prior state."""

    dataset_id: DatasetId
    config_id: ConfigId
    calibration_id: str = Field(min_length=1, max_length=128)
    """Identifies the posterior samples the optimizer averages KPI over."""

    mode: OptimizationMode = "best_mean"
    kpi: str = Field(default="total_sales", min_length=1, max_length=64)
    """Named KPI from :mod:`abm.studies.kpi`. MVP supports 'total_sales'."""

    n_alloc: int = Field(ge=1, le=256)
    total_budget: float = Field(gt=0.0)
    n_posterior_samples: int = Field(default=32, ge=1, le=1024)
    max_iter: int = Field(default=200, ge=1, le=5000)
    nroy_samples_key: str | None = None


class OptimizationSubmitResponse(BaseModel):
    """202 response for POST /optimizations."""

    model_config = ConfigDict(extra="forbid")

    optimization_id: OptimizationId
    status: OptimizationStatus
    deduplicated: bool = False


class OptimizationInfo(BaseModel):
    """GET /optimizations/{id} response."""

    model_config = ConfigDict(extra="forbid")

    optimization_id: OptimizationId
    dataset_id: DatasetId
    config_id: ConfigId
    calibration_id: str
    mode: OptimizationMode
    kpi: str
    n_alloc: int
    total_budget: float
    status: OptimizationStatus
    created_at: datetime
    completed_at: datetime | None = None
    error: str | None = None
    manifest_key: str | None = None
    allocation_key: str | None = None
    worst_case_bound_key: str | None = None


class OptimizationSummary(BaseModel):
    """Row in GET /optimizations."""

    model_config = ConfigDict(extra="forbid")

    optimization_id: OptimizationId
    calibration_id: str
    mode: OptimizationMode
    status: OptimizationStatus
    created_at: datetime


__all__ = [
    "OptimizationInfo",
    "OptimizationMode",
    "OptimizationStatus",
    "OptimizationSubmit",
    "OptimizationSubmitResponse",
    "OptimizationSummary",
]
