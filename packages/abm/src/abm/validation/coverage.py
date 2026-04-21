"""PPI coverage reporter on holdout periods (T4.7).

At ``alpha`` credible level (50%, 90%), the fraction of held-out observed
moments inside the empirical ``alpha``-posterior-predictive interval must
be within ``tolerance`` of ``alpha``. A nominal 90% PPI that only covers
60% of holdout cells is a sign the posterior understates predictive
uncertainty -- the model is overconfident.

The reporter returns a :class:`ValidationReport` whose ``metrics`` include
per-alpha empirical coverage plus a boolean pass flag.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import jax.numpy as jnp
import numpy as np

from abm.calibration.smm.param_space import ParamSpace
from abm.kernel.types import Params
from abm.observation.moments import Moments
from abm.validation.holdout import HoldoutSplit
from abm.validation.report import ValidationReport

__all__ = ["posterior_coverage_report"]

SimFn = Callable[[Params], Moments]


def posterior_coverage_report(
    posterior_samples_flat: np.ndarray,
    sim_fn: SimFn,
    space: ParamSpace,
    m_obs: Moments,
    split: HoldoutSplit,
    *,
    alphas: Sequence[float] = (0.5, 0.9),
    max_samples: int = 100,
    coverage_tolerance: float = 0.05,
) -> ValidationReport:
    """Empirical PPI coverage on holdout cells.

    The holdout split is applied to the ``(T, B, R)`` cell grid; moments
    whose ``(t, b, r)`` lands in ``split.holdout_cell_mask()`` are checked
    for coverage. The split is assumed compatible with the moment layout
    (one block per ``[T, B, R]`` tensor; see :mod:`abm.observation.moments`).
    """
    flat = np.asarray(posterior_samples_flat)
    if flat.ndim != 2:
        raise ValueError(f"posterior_samples_flat must be (S, D), got {flat.shape}")
    n = min(flat.shape[0], max_samples)
    sim_stacked: list[np.ndarray] = []
    for row in flat[:n]:
        sim_stacked.append(
            np.asarray(sim_fn(space.from_unconstrained(jnp.asarray(row))).values)
        )
    stacked = np.stack(sim_stacked, axis=0)  # (n, M)
    obs_vals = np.asarray(m_obs.values)

    holdout_cell_mask = split.holdout_cell_mask().reshape(-1)
    # Holdout mask needs to be broadcast across moment blocks; each block
    # is one (T, B, R) tensor flattened.
    n_blocks = len(m_obs.block_spec)
    holdout_full = np.tile(holdout_cell_mask, n_blocks)
    if holdout_full.size != obs_vals.size:
        raise ValueError(
            f"holdout mask size {holdout_full.size} doesn't match moments "
            f"size {obs_vals.size} -- blocks may not all be (T, B, R)"
        )

    coverage: dict[float, float] = {}
    passed_all = True
    for alpha in alphas:
        q_lo = (1 - alpha) / 2
        q_hi = 1 - q_lo
        lo = np.quantile(stacked, q_lo, axis=0)
        hi = np.quantile(stacked, q_hi, axis=0)
        covered = (obs_vals >= lo) & (obs_vals <= hi)
        total_held = int(holdout_full.sum())
        hits = int((covered & holdout_full).sum())
        frac = hits / max(total_held, 1)
        coverage[float(alpha)] = frac
        if abs(frac - alpha) > coverage_tolerance:
            passed_all = False

    summary_bits = [
        f"{int(100 * a)}% PPI: {coverage[a]:.1%} coverage"
        for a in alphas
    ]
    summary = (
        f"holdout={split.name} ({split.n_holdout} cells); "
        + "; ".join(summary_bits)
        + f"; tolerance +/- {coverage_tolerance:.0%}"
    )
    passed = bool(passed_all)
    metrics: dict[str, float | int | str | None] = {
        "n_samples_used": int(n),
        "n_holdout_cells": int(holdout_full.sum()),
        "coverage_tolerance": coverage_tolerance,
    }
    for a, v in coverage.items():
        metrics[f"coverage_{round(100 * a)}"] = float(v)
    return ValidationReport(
        check_name="coverage",
        passed=passed,
        summary=summary,
        metrics=metrics,
    )
