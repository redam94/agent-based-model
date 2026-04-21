"""Structural invariance (Lucas) check (T4.9).

Refit the model on disjoint regime windows (pre / post a known regime
change) and compare the recovered parameters. Any ``theta_d`` whose
posterior mean moves by more than ``2 * sigma_combined`` between regimes
is structurally non-invariant in that direction -- the model is not
capturing the right mechanism.

Distinct from the holdout test (T4.5/T4.7), which is about forecast
accuracy. Invariance is about *parameter stability* -- can the same
physical model explain both regimes with the same theta? A model that
forecasts well but has unstable theta is still a bad counterfactual
engine, because intervening on that theta means something different
between regimes.

This module provides the comparison logic; the caller fits the two
regimes separately and passes the resulting posterior samples in.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from abm.validation.report import ValidationReport

__all__ = ["invariance_check"]


def invariance_check(
    samples_regime_a: np.ndarray,
    samples_regime_b: np.ndarray,
    parameter_names: Sequence[str],
    *,
    sigma_threshold: float = 2.0,
    max_allowed_violations: int = 0,
) -> ValidationReport:
    """Compare posterior samples across two regimes.

    ``samples_regime_a`` / ``_b`` are ``(N_a, D)`` / ``(N_b, D)`` flat
    posterior-sample arrays for the same parameter vector. Each parameter
    is flagged if ``|mean_a - mean_b| > sigma_threshold * sigma_combined``
    where ``sigma_combined = sqrt(var_a + var_b)``.

    ``max_allowed_violations`` gates the ``passed`` flag. Default 0 is
    strict -- *any* parameter moving more than 2 sigma between regimes
    breaks the check. Relax with care.
    """
    if samples_regime_a.ndim != 2 or samples_regime_b.ndim != 2:
        raise ValueError("both sample arrays must be 2-D (N, D)")
    if samples_regime_a.shape[1] != samples_regime_b.shape[1]:
        raise ValueError(
            f"D mismatch: {samples_regime_a.shape[1]} vs {samples_regime_b.shape[1]}"
        )
    D = samples_regime_a.shape[1]
    if len(parameter_names) != D:
        raise ValueError(
            f"parameter_names length {len(parameter_names)} != D {D}"
        )

    mean_a = samples_regime_a.mean(axis=0)
    mean_b = samples_regime_b.mean(axis=0)
    var_a = samples_regime_a.var(axis=0, ddof=1)
    var_b = samples_regime_b.var(axis=0, ddof=1)
    sigma_combined = np.sqrt(np.maximum(var_a + var_b, 1e-12))
    drift = np.abs(mean_a - mean_b) / sigma_combined
    violators = drift > sigma_threshold
    n_violations = int(violators.sum())
    passed = n_violations <= max_allowed_violations

    per_param: dict[str, dict[str, Any]] = {}
    for d, name in enumerate(parameter_names):
        per_param[name] = {
            "mean_a": float(mean_a[d]),
            "mean_b": float(mean_b[d]),
            "sigma_combined": float(sigma_combined[d]),
            "drift_sigma_units": float(drift[d]),
            "violates": bool(violators[d]),
        }

    summary = (
        f"{n_violations}/{D} parameters drifted > {sigma_threshold}-sigma "
        f"between regimes (threshold: <= {max_allowed_violations} violations)."
    )
    return ValidationReport(
        check_name="invariance",
        passed=bool(passed),
        summary=summary,
        metrics={
            "n_parameters": D,
            "n_violations": n_violations,
            "sigma_threshold": sigma_threshold,
            "max_allowed_violations": max_allowed_violations,
            "max_drift_sigma_units": float(drift.max()),
        },
        blocks={"per_parameter": per_param},
    )
