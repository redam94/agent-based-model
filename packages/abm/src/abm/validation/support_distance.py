"""Support-distance check (T4.11).

A counterfactual scenario that sits outside the support of the training
data is an extrapolation, not a prediction. We compute the Mahalanobis
distance of the scenario's spend vector against the training design
matrix and classify the scenario as ``inside / boundary / outside``.

API boundary enforcement (from the Scenario contract in
:mod:`abm.config.models`): a scenario classified ``outside`` must set
``acknowledged_extrapolation=True`` to serialize. That check lives on
the API side; this module computes the classification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from abm.validation.report import ValidationReport

__all__ = [
    "EnvelopeClass",
    "SupportDistanceResult",
    "classify_support_distance",
    "support_distance_report",
]

EnvelopeClass = Literal["inside", "boundary", "outside"]


@dataclass(frozen=True)
class SupportDistanceResult:
    mahalanobis: float
    envelope_class: EnvelopeClass
    inside_threshold: float
    outside_threshold: float


def classify_support_distance(
    scenario_vec: np.ndarray,
    training_matrix: np.ndarray,
    *,
    inside_quantile: float = 0.9,
    outside_quantile: float = 0.99,
    ridge: float = 1e-6,
) -> SupportDistanceResult:
    """Mahalanobis distance of ``scenario_vec`` vs rows of ``training_matrix``.

    Thresholds derive from the empirical distribution of Mahalanobis
    distances *within* the training set. Roughly:
    * ``inside``  : ``M(scenario) <= inside_quantile`` of training distances
    * ``boundary``: between inside and outside quantiles
    * ``outside`` : ``M(scenario) > outside_quantile`` of training distances

    Defaults 0.9 / 0.99 are conservative; tighten for safety-critical use
    (0.75 / 0.95) or loosen for exploratory studies (0.95 / 0.999).
    """
    X = np.asarray(training_matrix, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"training_matrix must be 2-D, got {X.shape}")
    if scenario_vec.ndim != 1 or scenario_vec.shape[0] != X.shape[1]:
        raise ValueError(
            f"scenario_vec shape {scenario_vec.shape} incompatible with "
            f"training_matrix columns {X.shape[1]}"
        )

    mu = X.mean(axis=0)
    centred = X - mu
    cov = centred.T @ centred / max(X.shape[0] - 1, 1)
    cov += ridge * np.eye(cov.shape[0])
    inv_cov = np.linalg.inv(cov)

    def _mahalanobis(v: np.ndarray) -> float:
        d = v - mu
        return float(np.sqrt(max(d @ inv_cov @ d, 0.0)))

    training_distances = np.array([_mahalanobis(row) for row in X])
    inside_thr = float(np.quantile(training_distances, inside_quantile))
    outside_thr = float(np.quantile(training_distances, outside_quantile))
    m = _mahalanobis(np.asarray(scenario_vec, dtype=np.float64))
    if m <= inside_thr:
        klass: EnvelopeClass = "inside"
    elif m <= outside_thr:
        klass = "boundary"
    else:
        klass = "outside"
    return SupportDistanceResult(
        mahalanobis=m,
        envelope_class=klass,
        inside_threshold=inside_thr,
        outside_threshold=outside_thr,
    )


def support_distance_report(
    result: SupportDistanceResult,
    *,
    acknowledged_extrapolation: bool = False,
) -> ValidationReport:
    """Wrap a :class:`SupportDistanceResult` in a :class:`ValidationReport`.

    ``passed`` mirrors the Scenario-contract rule: outside-envelope
    scenarios fail the check unless explicitly acknowledged.
    """
    if result.envelope_class == "outside" and not acknowledged_extrapolation:
        passed = False
        summary = (
            f"scenario is OUTSIDE training support "
            f"(Mahalanobis {result.mahalanobis:.3f} > {result.outside_threshold:.3f}); "
            "acknowledged_extrapolation must be True to proceed."
        )
    else:
        passed = True
        summary = (
            f"scenario envelope class: {result.envelope_class} "
            f"(Mahalanobis {result.mahalanobis:.3f}; "
            f"inside<= {result.inside_threshold:.3f}, "
            f"outside> {result.outside_threshold:.3f})"
        )
        if result.envelope_class == "outside":
            summary += " (acknowledged)"
    return ValidationReport(
        check_name="support_distance",
        passed=passed,
        summary=summary,
        metrics={
            "mahalanobis": result.mahalanobis,
            "envelope_class": result.envelope_class,
            "inside_threshold": result.inside_threshold,
            "outside_threshold": result.outside_threshold,
            "acknowledged_extrapolation": bool(acknowledged_extrapolation),
        },
    )
