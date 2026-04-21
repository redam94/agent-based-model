"""Posterior-calibration diagnostics (T3.31): SBC + TARP.

These two live-test whether a posterior *estimator* is well-calibrated,
independent of the task-level recovery harness (T3.30). SBC and TARP
operate on pairs ``(theta_i, samples_i)`` where ``theta_i`` is a draw from
the prior and ``samples_i`` is the posterior the estimator returned when
given data simulated from ``theta_i``.

Fake-posterior wiring
---------------------
This module **does not** bind to ``sbi`` / PyTorch. It consumes pairs of
ndarrays so the T3.31 pipeline can be exercised end-to-end in this
session even without a trained flow — the T3.26 PyTorch wiring (next
session) will feed real ``sbi`` samples into these same diagnostics.

Simulation-based calibration (SBC)
----------------------------------
For each dimension ``d`` of ``theta``, compute the rank of ``theta_i[d]``
among the posterior samples ``samples_i[:, d]``. Under a well-calibrated
posterior, ranks are uniform over ``[0, S]`` where ``S`` is the sample
count; histograms that pile at the edges mean the posterior is too
narrow, interior piles mean too wide.

TARP (Test of Accuracy with Random Points)
------------------------------------------
Coverage-based: for a grid of credibility levels alpha in (0, 1), what
fraction of true ``theta_i`` land inside the alpha-credible region
constructed from ``samples_i``? A well-calibrated posterior has
``coverage(alpha) == alpha`` to within sampling error. Deviations per
alpha give a calibration curve.

We implement a distance-to-reference-point TARP variant:

1. Pick a random reference point for each pair (uniform over prior).
2. Distances ``d(theta_i, ref_i)`` vs distances ``d(samples_i, ref_i)``.
3. The empirical CDF of ``d(theta_i, ref_i)`` vs the expected
   distribution under the posterior gives the coverage curve.

Reference: Lemos et al., "Sampling-Based Accuracy Testing of Posterior
Estimators for General Inference," 2023.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray

__all__ = [
    "SBCReport",
    "TARPReport",
    "sbc_ranks",
    "sbc_uniformity",
    "tarp_coverage",
]


# ---------------------------------------------------------------------------
# SBC
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SBCReport:
    ranks: Float[Array, "N D"]
    """Rank of each true theta in its posterior sample cloud, per parameter."""
    ks_statistic: Float[Array, "D"]
    """Per-dimension Kolmogorov-Smirnov distance vs uniform."""
    uniform_pvalue_approx: Float[Array, "D"]
    """Approximate p-value under the null of uniform ranks."""
    n_pairs: int
    n_samples_per_pair: int


def sbc_ranks(
    theta_true: Float[Array, "N D"],
    posterior_samples: Float[Array, "N S D"],
) -> Float[Array, "N D"]:
    """Rank of each true ``theta_i[d]`` among ``posterior_samples[i, :, d]``."""
    # Rank per dimension: count posterior samples <= theta_true
    cmp = posterior_samples <= theta_true[:, None, :]
    return jnp.asarray(jnp.sum(cmp, axis=1))


def sbc_uniformity(
    theta_true: Float[Array, "N D"],
    posterior_samples: Float[Array, "N S D"],
) -> SBCReport:
    """Rank + KS-vs-uniform per dimension.

    Approximate p-value uses the Kolmogorov-Smirnov one-sample distribution;
    for N pairs, ``p approx exp(-2 * N * D_ks^2)`` (Dvoretzky-Kiefer-Wolfowitz
    upper bound). Exact CDF requires scipy — this is good enough for a
    diagnostic surfaced on a run card.
    """
    N, S, D = posterior_samples.shape
    ranks = sbc_ranks(theta_true, posterior_samples)
    # Empirical CDF of ranks (normalised to [0, 1]) vs uniform CDF
    r_np = np.asarray(ranks) / S
    ks_list: list[float] = []
    p_list: list[float] = []
    for d in range(D):
        sorted_r = np.sort(r_np[:, d])
        u_cdf = np.arange(1, N + 1) / N
        ks = float(np.max(np.abs(sorted_r - u_cdf)))
        p = float(np.exp(-2 * N * ks * ks))
        ks_list.append(ks)
        p_list.append(p)
    return SBCReport(
        ranks=ranks,
        ks_statistic=jnp.asarray(ks_list),
        uniform_pvalue_approx=jnp.asarray(p_list),
        n_pairs=N,
        n_samples_per_pair=S,
    )


# ---------------------------------------------------------------------------
# TARP
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TARPReport:
    alphas: Float[Array, "A"]
    coverage: Float[Array, "A"]
    """Empirical coverage at each alpha; ideal: coverage == alpha."""
    max_deviation: float
    """``max |coverage - alpha|`` — a scalar calibration error."""
    passed: bool
    """True when ``max_deviation <= tolerance``."""


def tarp_coverage(
    theta_true: Float[Array, "N D"],
    posterior_samples: Float[Array, "N S D"],
    *,
    reference_draws: Float[Array, "N D"],
    alphas: Float[Array, "A"] | None = None,
    tolerance: float = 0.05,
) -> TARPReport:
    """Distance-to-reference TARP coverage.

    For each pair ``i``, compute
        r_true_i = ||theta_true_i - ref_i||
        r_post_i[s] = ||posterior_samples[i, s] - ref_i||
    and let ``p_i = mean(r_post_i <= r_true_i)``. Under a well-calibrated
    posterior, the distribution of ``p_i`` across pairs is uniform, so
    ``P(p_i <= alpha) = alpha``. We check that at each ``alpha``.
    """
    if alphas is None:
        alphas = jnp.linspace(0.05, 0.95, 19)

    # Euclidean distance; posterior-broadcast reference.
    r_true = jnp.linalg.norm(theta_true - reference_draws, axis=1)  # (N,)
    diff = posterior_samples - reference_draws[:, None, :]
    r_post = jnp.linalg.norm(diff, axis=2)  # (N, S)
    p_each = jnp.mean(r_post <= r_true[:, None], axis=1)  # (N,)
    coverage = jnp.asarray(
        [float(jnp.mean(p_each <= a)) for a in np.asarray(alphas)]
    )
    deviation = float(jnp.max(jnp.abs(coverage - alphas)))
    return TARPReport(
        alphas=alphas,
        coverage=coverage,
        max_deviation=deviation,
        passed=deviation <= tolerance,
    )


# ---------------------------------------------------------------------------
# Fake-posterior utility (de-risks the interface before T3.26 lands)
# ---------------------------------------------------------------------------


def fake_well_calibrated_posterior(
    theta_true: Float[Array, "N D"],
    *,
    sigma: float,
    n_samples: int,
    key: PRNGKeyArray,
) -> Float[Array, "N S D"]:
    """Gaussian cloud around each ``theta_true`` with variance ``sigma^2``.

    Useful for end-to-end testing of SBC / TARP plumbing — a well-calibrated
    posterior must pass the diagnostics up to sampling noise. Returning this
    from a test is a cheap way to verify the diagnostic code doesn't have
    sign errors or axis bugs.
    """
    N, D = theta_true.shape
    noise = jax.random.normal(key, shape=(N, n_samples, D)) * sigma
    return jnp.asarray(theta_true[:, None, :] + noise)
