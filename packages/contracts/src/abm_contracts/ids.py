"""Typed identifier aliases. Runtime-checked via pydantic StringConstraints."""

from __future__ import annotations

from typing import Annotated

from pydantic import StringConstraints

# SHA256 hex digest (lowercase) — 64 chars. Dataset, config, and run ids are
# all content-addressed fingerprints so the type can be reused.
ContentId = Annotated[
    str,
    StringConstraints(strip_whitespace=True, to_lower=True, pattern=r"^[0-9a-f]{64}$"),
]

DatasetId = ContentId
ConfigId = ContentId
RunId = ContentId

# Scenarios and optimizations are user-given names plus a short hash; we keep
# them free-form so analysts can pick readable IDs. Forbid slashes and nulls
# so IDs stay filesystem-safe.
SlugId = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.\-]+$"),
]

ScenarioId = SlugId
OptimizationId = SlugId
StudyId = SlugId


__all__ = [
    "ConfigId",
    "ContentId",
    "DatasetId",
    "OptimizationId",
    "RunId",
    "ScenarioId",
    "SlugId",
    "StudyId",
]
