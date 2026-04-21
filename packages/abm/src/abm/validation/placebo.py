"""Placebo intervention check (T4.8).

Apply a scenario intervention on a period *known* to be unaffected by it
(e.g., before the intervention was introduced). The prediction should not
materially differ from the baseline run. A non-trivial change is evidence
of leakage or a spurious mechanism in the kernel.

What "material" means is a tolerance: the per-moment absolute delta must
stay under ``tolerance`` * scale, where scale is the baseline moment
magnitude. Default tolerance 5% is a conventional bar; tighten when the
use case demands stricter controls (regulated markets, A/B backtests).
"""

from __future__ import annotations

import numpy as np

from abm.observation.moments import Moments
from abm.validation.report import ValidationReport

__all__ = ["placebo_check"]


def placebo_check(
    baseline_moments: Moments,
    scenario_moments: Moments,
    *,
    tolerance: float = 0.05,
    scale_floor: float = 1e-6,
) -> ValidationReport:
    """Compare baseline vs scenario simulations over an unaffected window.

    ``baseline_moments`` and ``scenario_moments`` must share layout (same
    block spec, same size). The caller is responsible for trimming both
    to the "unaffected" period window; this function just compares what
    it's given.

    Pass criterion: ``max_relative_delta <= tolerance`` where the relative
    delta for each moment is ``|delta| / max(|baseline|, scale_floor)``.
    """
    if baseline_moments.block_spec != scenario_moments.block_spec:
        raise ValueError("baseline and scenario moment layouts differ")
    base = np.asarray(baseline_moments.values)
    sce = np.asarray(scenario_moments.values)
    delta = np.abs(sce - base)
    scale = np.maximum(np.abs(base), scale_floor)
    rel = delta / scale
    max_rel = float(rel.max())
    mean_rel = float(rel.mean())
    passed = max_rel <= tolerance

    return ValidationReport(
        check_name="placebo",
        passed=bool(passed),
        summary=(
            f"max relative delta {max_rel:.3%}, mean {mean_rel:.3%} "
            f"(tolerance {tolerance:.0%}) over {base.size} moments"
        ),
        metrics={
            "max_relative_delta": max_rel,
            "mean_relative_delta": mean_rel,
            "tolerance": tolerance,
            "n_moments": int(base.size),
        },
    )
