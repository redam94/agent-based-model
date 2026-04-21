"""Natural-experiment backtest (T4.12).

Pull a known intervention out of training, fit the model on the remaining
data, then predict the period containing the intervention. If the point
prediction and its credible interval cover the observed post-intervention
outcome, the model has earned some credibility on interventions of that
shape.

Scope
-----
This module measures coverage of a single point estimate against observed
outcomes at the holdout period. Multi-intervention backtests are a
follow-up (a loop over this check).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from abm.validation.report import ValidationReport

__all__ = ["NaturalExperimentResult", "natural_experiment_report"]


@dataclass(frozen=True)
class NaturalExperimentResult:
    observed: float
    prediction_mean: float
    prediction_q05: float
    prediction_q95: float
    intervention_label: str


def natural_experiment_report(
    observed: float,
    prediction_samples: np.ndarray,
    *,
    intervention_label: str = "intervention",
    alpha: float = 0.9,
    require_in_interval: bool = True,
) -> ValidationReport:
    """Check whether ``observed`` sits inside the predicted credible interval.

    ``prediction_samples`` is a 1-D array of posterior-predictive draws
    for the KPI at the held-out intervention period. The central
    ``alpha``-credible interval is computed; ``require_in_interval=True``
    fails the check when ``observed`` falls outside.
    """
    samples = np.asarray(prediction_samples, dtype=np.float64)
    if samples.ndim != 1:
        raise ValueError(f"prediction_samples must be 1-D, got {samples.shape}")
    q_lo = (1 - alpha) / 2
    q_hi = 1 - q_lo
    lo = float(np.quantile(samples, q_lo))
    hi = float(np.quantile(samples, q_hi))
    mean = float(samples.mean())
    covered = lo <= observed <= hi
    passed = (not require_in_interval) or covered
    summary = (
        f"{intervention_label}: observed={observed:.4f}, "
        f"predicted mean={mean:.4f}, {int(100 * alpha)}% PPI=[{lo:.4f}, {hi:.4f}]; "
        + ("IN" if covered else "OUT OF") + " interval"
    )
    return ValidationReport(
        check_name="natural_experiment",
        passed=bool(passed),
        summary=summary,
        metrics={
            "intervention_label": intervention_label,
            "observed": observed,
            "prediction_mean": mean,
            "prediction_q_low": lo,
            "prediction_q_high": hi,
            "alpha": alpha,
            "covered": bool(covered),
        },
    )
