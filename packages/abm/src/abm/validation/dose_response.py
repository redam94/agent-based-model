"""Dose-response monotonicity check (T4.10).

Scale a single channel's spend by a small grid (default -20% / 0% / +20%)
and verify that a target KPI (brand sales, reach, share) responds
monotonically. Non-monotonicity is a red flag: MMM-style models should
not predict that spending more produces *less* of the outcome -- it's a
sign of pathological Hill parameters, bad optimisation, or a bug in the
exposure chain.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from abm.validation.report import ValidationReport

__all__ = ["DoseResponsePoint", "dose_response_check"]


@dataclass(frozen=True)
class DoseResponsePoint:
    factor: float
    """Spend multiplier (1.0 = baseline, 1.2 = +20%)."""
    kpi: float
    """Scalar KPI value at this factor."""


def dose_response_check(
    kpi_evaluator: Callable[[float], float],
    *,
    factors: Sequence[float] = (0.8, 1.0, 1.2),
    tolerance: float = 1e-6,
) -> ValidationReport:
    """Evaluate ``kpi_evaluator(factor)`` at each grid point and check monotone.

    ``kpi_evaluator(factor)`` is the caller's responsibility -- it scales
    spend for the target channel by ``factor`` and returns a scalar KPI.
    The check is *non-decreasing* by default (more spend -> more KPI, or
    at worst equal). If your KPI is share that can decrease when a
    competitor also increases spend, adjust the caller to control for
    that -- this function just measures monotonicity of the grid it's
    handed.
    """
    sorted_factors = sorted(factors)
    points = [DoseResponsePoint(f, float(kpi_evaluator(f))) for f in sorted_factors]
    violations = 0
    for i in range(1, len(points)):
        if points[i].kpi < points[i - 1].kpi - tolerance:
            violations += 1
    passed = violations == 0
    summary = (
        f"dose-response over factors {list(sorted_factors)}: "
        f"{violations} monotonicity violation(s)."
    )
    metrics: dict[str, float | int | str | None] = {
        "n_factors": len(factors),
        "n_violations": int(violations),
        "tolerance": tolerance,
    }
    for p in points:
        metrics[f"kpi_at_{p.factor:.2f}x"] = p.kpi
    return ValidationReport(
        check_name="dose_response",
        passed=bool(passed),
        summary=summary,
        metrics=metrics,
    )
