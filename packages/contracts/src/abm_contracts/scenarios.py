"""Contracts for ``/scenarios`` endpoints.

A scenario is a named counterfactual: per-channel spend multipliers applied
on top of a baseline dataset. The support-distance classification labels
whether the multipliers stay within the training design envelope -- an
``extrapolation`` scenario requires ``acknowledged_extrapolation=true`` to
be publishable via any downstream endpoint that reads it.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .ids import ScenarioId

SupportClass = Literal["in_sample", "interpolation", "extrapolation", "unknown"]


class ScenarioSubmit(BaseModel):
    """POST /scenarios request body."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: ScenarioId
    description: str = Field(default="", max_length=512)
    spend_multipliers: dict[str, float] = Field(default_factory=dict)
    """Per-channel multipliers; missing channels default to 1.0."""
    acknowledged_extrapolation: bool = False


class ScenarioInfo(BaseModel):
    """GET /scenarios/{id} response."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: ScenarioId
    description: str
    spend_multipliers: dict[str, float]
    acknowledged_extrapolation: bool
    support_class: SupportClass
    created_at: datetime


class ScenarioSummary(BaseModel):
    """Row in GET /scenarios."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: ScenarioId
    support_class: SupportClass
    created_at: datetime


__all__ = [
    "ScenarioInfo",
    "ScenarioSubmit",
    "ScenarioSummary",
    "SupportClass",
]
