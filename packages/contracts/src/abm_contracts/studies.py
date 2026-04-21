"""Contracts for ``/studies`` endpoints.

A study is a one-shot scientific analysis over a calibration: sensitivity
(sobol / morris), sweep (lhs), UQ fan chart, power curve, prior-sensitivity.
Submit enqueues a worker task keyed by ``kind``; per-kind bodies land in
follow-up sessions (T5.1 study launcher + the existing per-kind modules
under :mod:`abm.studies`).
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .ids import StudyId

StudyKind = Literal[
    "sobol",
    "morris",
    "lhs",
    "uq",
    "hm_wave",
    "power",
    "prior_sensitivity",
]

StudyStatus = Literal["queued", "running", "completed", "failed", "cancelled"]


class StudySubmit(BaseModel):
    """POST /studies request body."""

    model_config = ConfigDict(extra="forbid")

    study_id: StudyId
    kind: StudyKind
    calibration_id: str = Field(min_length=1, max_length=128)
    dataset_id: str | None = None
    """Required for kernel-driven kinds (sobol / morris / uq / power)."""
    config_id: str | None = None
    """Required for kernel-driven kinds (sobol / morris / uq / power)."""
    n_samples: int = Field(default=256, ge=16, le=65536)
    extras: dict[str, float] = Field(default_factory=dict)


class StudyInfo(BaseModel):
    """GET /studies/{id} response."""

    model_config = ConfigDict(extra="forbid")

    study_id: StudyId
    kind: StudyKind
    calibration_id: str
    n_samples: int
    status: StudyStatus
    created_at: datetime
    completed_at: datetime | None = None
    error: str | None = None
    manifest_key: str | None = None


class StudySummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    study_id: StudyId
    kind: StudyKind
    status: StudyStatus
    created_at: datetime


__all__ = [
    "StudyInfo",
    "StudyKind",
    "StudyStatus",
    "StudySubmit",
    "StudySummary",
]
