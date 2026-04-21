"""Shared ``ValidationReport`` shape used by every validator in P4.

One pattern across PPC, coverage, placebo, invariance, support-distance etc.
so the publish gate (T4.14) can treat all of them uniformly without per-
validator adapters.

Shape
-----
Every validator returns a ``ValidationReport`` with:

* ``passed: bool`` — the single bit the gate reads.
* ``check_name: str`` — human label for logs and UI ("PPC", "Coverage 50/90").
* ``summary: str`` — one-line verdict suitable for error messages.
* ``metrics: dict[str, float | int | str | None]`` — scalar payload. Use
  for everything the UI renders as numbers; do not stuff nested structures
  here.
* ``blocks: dict[str, dict[...]] | None`` — optional per-block detail for
  validators that report at moment-block granularity (e.g. coverage per
  funnel_awareness vs brand_sales). ``None`` when the check produces a
  single aggregate.

Serialisation
-------------
``to_json_dict()`` returns a plain-Python dict that ``json.dumps`` accepts.
Arrays and numpy scalars are coerced to floats / lists there, never stored
on the report itself — the gate writes the JSON, so keeping coercion in
one place avoids scattering ``float(...)`` calls across validators.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["ValidationReport", "write_report_json"]


@dataclass(frozen=True)
class ValidationReport:
    """Structured pass / fail output from any P4 validator."""

    check_name: str
    passed: bool
    summary: str
    metrics: Mapping[str, float | int | str | None] = field(default_factory=dict)
    blocks: Mapping[str, Mapping[str, Any]] | None = None

    def to_json_dict(self) -> dict[str, Any]:
        """Plain-dict form for JSON serialisation."""
        return {
            "check_name": self.check_name,
            "passed": bool(self.passed),
            "summary": self.summary,
            "metrics": {k: _coerce(v) for k, v in self.metrics.items()},
            "blocks": (
                {k: {kk: _coerce(vv) for kk, vv in v.items()} for k, v in self.blocks.items()}
                if self.blocks is not None
                else None
            ),
        }


def _coerce(v: Any) -> Any:
    """Coerce numpy / jax scalars and small arrays to plain Python for JSON."""
    if v is None:
        return None
    if isinstance(v, (bool, str, int)):
        return v
    if isinstance(v, float):
        return None if math.isnan(v) else v
    # numpy / jax scalars
    try:
        fv = float(v)
        return None if math.isnan(fv) else fv
    except (TypeError, ValueError):
        pass
    # sequences — coerce elementwise, but only keep small ones in a report
    try:
        it = iter(v)
        return [_coerce(x) for x in it]
    except TypeError:
        return str(v)


def write_report_json(
    report: ValidationReport,
    path: str | Path,
) -> None:
    """Write one report to ``path``. Parents are created as needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        json.dump(report.to_json_dict(), f, indent=2)
