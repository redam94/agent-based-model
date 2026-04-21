"""Contracts for ``/calibrations`` endpoints.

A calibration is the HM + SBI + HMC pipeline that produces a posterior
over model parameters. Submit enqueues a worker task; the task writes
``calibrations/{id}/posterior.parquet`` + manifests + validation reports.

MVP worker body is NotImplemented -- real calibration requires wiring
HM waves / SBI training / HMC finisher + persistence. The endpoint is
real so that downstream services (/optimizations) can point to a known
``calibration_id`` and the UI can watch status transitions.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .ids import ConfigId, DatasetId, SlugId

CalibrationStatus = Literal["queued", "running", "completed", "failed", "cancelled"]
CalibrationId = SlugId


class CalibrationSubmit(BaseModel):
    """POST /calibrations request body."""

    model_config = ConfigDict(extra="forbid")

    calibration_id: CalibrationId
    dataset_id: DatasetId
    config_id: ConfigId
    n_waves: int = Field(default=4, ge=1, le=10)
    n_posterior_samples: int = Field(default=1024, ge=64, le=16384)


class CalibrationSubmitResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    calibration_id: CalibrationId
    status: CalibrationStatus
    deduplicated: bool = False


class CalibrationInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    calibration_id: CalibrationId
    dataset_id: DatasetId
    config_id: ConfigId
    n_waves: int
    status: CalibrationStatus
    created_at: datetime
    completed_at: datetime | None = None
    error: str | None = None
    manifest_key: str | None = None


class CalibrationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    calibration_id: CalibrationId
    status: CalibrationStatus
    created_at: datetime


__all__ = [
    "CalibrationId",
    "CalibrationInfo",
    "CalibrationStatus",
    "CalibrationSubmit",
    "CalibrationSubmitResponse",
    "CalibrationSummary",
]
