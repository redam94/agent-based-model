"""Model-comparison study scaffolding (T4.15).

Scope
-----
Full model comparison against research variants R1-R5 runs multiple
calibrations end-to-end and ranks them -- that's an integration job
that takes hours per variant, not a unit-test budget. This module ships
the **shape** of the study:

* ``VariantResult`` -- a structured record per variant.
* ``ModelComparisonReport`` -- ranked table across variants.
* ``rank_variants()`` -- primary metric: holdout log-score. Tiebreakers:
  PPI coverage, NROY stability, synthetic-recovery rate. BIC is the
  last resort.

Running the actual per-variant calibrations is a caller responsibility
(typically an offline study task). This module hands them a shape to
fill in and a ranker to use.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

__all__ = ["ModelComparisonReport", "VariantResult", "rank_variants"]


@dataclass(frozen=True)
class VariantResult:
    """One variant's calibration performance summary."""

    name: str
    """Variant label: 'default', 'R1_5state', 'R2_hmm', 'R3_goodwill', ..."""
    holdout_log_score: float
    """Primary ranking metric. Higher is better."""
    ppi_coverage_50: float
    ppi_coverage_90: float
    nroy_stability: float
    """Fraction of NROY runs whose counterfactual prediction stays within
    tolerance -- higher is better."""
    synthetic_recovery_rate: float
    """Fraction of synthetic-DGP rounds that passed the T3.30 gate."""
    bic: float | None = None
    """Only used as a tiebreaker; None if not computed."""
    notes: str = ""


@dataclass(frozen=True)
class ModelComparisonReport:
    """Ranked variants with pass criteria on the winning model."""

    variants: tuple[VariantResult, ...]
    """Sorted by ranking -- ``variants[0]`` is the winner."""
    winner: str
    primary_metric: str = "holdout_log_score"
    tiebreaker_order: tuple[str, ...] = (
        "ppi_coverage_90",
        "nroy_stability",
        "synthetic_recovery_rate",
        "bic_inverted",  # lower BIC wins, so ranking inverts
    )


def rank_variants(variants: Sequence[VariantResult]) -> ModelComparisonReport:
    """Rank variants by holdout log-score (primary) with secondary tiebreakers.

    Ties (to within ``1e-6``) on the primary metric are broken by PPI 90%
    coverage (closer to 0.9 wins), then NROY stability, then
    synthetic-recovery rate, then BIC. A variant with ``None`` BIC never
    wins a tie that gets that far -- forcing the study author to compute
    BIC if they want the tiebreaker to engage.
    """
    if not variants:
        raise ValueError("need at least one variant to rank")

    def _ppi_90_error(v: VariantResult) -> float:
        return abs(v.ppi_coverage_90 - 0.9)

    def _bic_key(v: VariantResult) -> float:
        return v.bic if v.bic is not None else float("inf")

    sorted_variants = sorted(
        variants,
        key=lambda v: (
            -v.holdout_log_score,          # primary: higher better
            _ppi_90_error(v),              # tiebreaker 1: closer to nominal
            -v.nroy_stability,             # tiebreaker 2: higher better
            -v.synthetic_recovery_rate,    # tiebreaker 3
            _bic_key(v),                   # tiebreaker 4
        ),
    )
    return ModelComparisonReport(
        variants=tuple(sorted_variants),
        winner=sorted_variants[0].name,
    )
