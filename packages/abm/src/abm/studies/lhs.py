"""Latin hypercube sampling (T5.3).

LHS stratifies each dimension into ``n`` equal-probability bins and draws
one sample per bin per dimension, then permutes. Gives better space-
filling coverage than pure uniform sampling for moderate ``n`` / ``d``,
at no additional cost.

We back this with ``scipy.stats.qmc.LatinHypercube`` since scipy is
already in our deps. A light wrapper adds bounds scaling + a coverage
metric so studies can report their design quality.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

__all__ = ["LHSResult", "latin_hypercube", "lhs_coverage_metric"]


@dataclass(frozen=True)
class LHSResult:
    samples: np.ndarray
    """``(n, d)`` samples in the configured bounds."""
    low: np.ndarray
    high: np.ndarray
    seed: int | None
    discrepancy: float
    """L2-star discrepancy: lower = better space-filling. Reported for the
    design-quality metric the study log surfaces."""


def latin_hypercube(
    n: int,
    low: np.ndarray,
    high: np.ndarray,
    *,
    seed: int | None = None,
    optimisation: str | None = "random-cd",
) -> LHSResult:
    """Draw ``n`` LHS samples scaled into ``[low, high]`` per dimension.

    ``optimisation="random-cd"`` enables scipy's random coordinate descent
    to reduce discrepancy; ``None`` gives a plain LHS which is slightly
    looser but deterministic without the optimiser.
    """
    low = np.asarray(low, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    if low.shape != high.shape or low.ndim != 1:
        raise ValueError(f"low/high must be matching 1-D, got {low.shape} / {high.shape}")
    if np.any(high <= low):
        raise ValueError("all high must exceed low")
    d = low.shape[0]
    sampler = qmc.LatinHypercube(d=d, seed=seed, optimization=optimisation)
    u = sampler.random(n=n)
    samples = qmc.scale(u, low, high)
    disc = float(qmc.discrepancy(u, method="L2-star"))
    return LHSResult(
        samples=samples,
        low=low,
        high=high,
        seed=seed,
        discrepancy=disc,
    )


def lhs_coverage_metric(samples: np.ndarray) -> float:
    """Min pairwise distance across rows -- simple space-filling diagnostic.

    Larger = better (points spread further apart). Complement to discrepancy;
    useful when comparing competing design seeds.
    """
    if samples.shape[0] < 2:
        return float("inf")
    diffs = samples[:, None, :] - samples[None, :, :]
    d2 = (diffs * diffs).sum(axis=-1)
    np.fill_diagonal(d2, np.inf)
    return float(np.sqrt(d2.min()))
