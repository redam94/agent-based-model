"""Synthetic-DGP recovery harness (T3.30, P3 gate).

Simulates ``N`` known ``theta*`` draws from the prior, runs the full
simulator + SNPE pipeline on each, and asserts posterior coverage:

1. **Point-estimate recovery on identified directions** -- posterior mean
   for each parameter must land within a tolerance of ``theta*`` in
   posterior-std-scaled distance.
2. **Credible-set coverage** -- for each ``alpha`` in (0, 1), the fraction
   of ``theta*`` inside the empirical ``alpha``-credible box from the
   posterior samples must be within ``coverage_tolerance`` of ``alpha``.

Design + scope
--------------
This module provides the *harness* -- the loop, the stats, the pass/fail
gate. The caller supplies ``simulate(theta)`` and ``train_and_sample``
closures, so the harness is kernel-agnostic (useful for unit tests that
swap in a toy simulator for speed).

**Budget note.** The exit criterion in the plan calls for N >= 50. Each
recovery round is one SNPE training pass, so ``N=50`` can take hours on
CPU with realistic training budgets. The harness accepts ``n_rounds`` as
a parameter and documents the recommended ``>= 50`` for production gates;
unit tests use ``n_rounds=5`` for fast signal.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "RecoveryReport",
    "run_recovery_harness",
]


SimulateFn = Callable[[np.ndarray], np.ndarray]
TrainAndSampleFn = Callable[[np.ndarray, int], np.ndarray]
"""Takes (x_obs, n_samples) -> posterior_samples of shape (n_samples, D)."""


@dataclass(frozen=True)
class RecoveryReport:
    n_rounds: int
    parameter_names: tuple[str, ...]
    theta_star: np.ndarray
    """(n_rounds, D)."""
    posterior_means: np.ndarray
    """(n_rounds, D)."""
    posterior_stds: np.ndarray
    """(n_rounds, D)."""
    point_estimate_error_std_units: np.ndarray
    """(n_rounds, D). |mean - theta*| / std."""
    credible_coverage: dict[float, float]
    """alpha -> empirical coverage fraction across rounds."""
    point_pass: bool
    coverage_pass: bool
    point_tolerance_std_units: float
    coverage_tolerance: float

    @property
    def passed(self) -> bool:
        return self.point_pass and self.coverage_pass


def run_recovery_harness(
    prior_sampler: Callable[[int], np.ndarray],
    simulate: SimulateFn,
    train_and_sample: TrainAndSampleFn,
    parameter_names: Sequence[str],
    *,
    n_rounds: int = 5,
    n_posterior_samples: int = 300,
    alphas: Sequence[float] = (0.5, 0.9),
    point_tolerance_std_units: float = 3.0,
    coverage_tolerance: float = 0.1,
) -> RecoveryReport:
    """Run the recovery loop and compute the pass / fail gate.

    The two sub-gates:
    * **point**: posterior mean within ``point_tolerance_std_units`` of
      ``theta*`` in units of posterior std, averaged across rounds and
      parameters.
    * **coverage**: empirical coverage at each ``alpha`` within
      ``coverage_tolerance`` of ``alpha``.

    Default ``point_tolerance_std_units=3.0`` is generous because the
    harness runs with modest SNPE training budgets; a production gate
    tightens to ~1-2 after the training budget is calibrated.
    """
    theta_star_list: list[np.ndarray] = []
    mean_list: list[np.ndarray] = []
    std_list: list[np.ndarray] = []
    # Store per-round samples for credible coverage
    samples_list: list[np.ndarray] = []

    theta_stars = prior_sampler(n_rounds)
    D = theta_stars.shape[1]
    if len(parameter_names) != D:
        raise ValueError(
            f"prior samples D={D} mismatches parameter_names "
            f"length {len(parameter_names)}"
        )

    for round_idx in range(n_rounds):
        theta = theta_stars[round_idx]
        x_obs = simulate(theta)
        posterior_samples = train_and_sample(x_obs, n_posterior_samples)
        if posterior_samples.shape != (n_posterior_samples, D):
            raise ValueError(
                f"train_and_sample returned {posterior_samples.shape}, "
                f"expected ({n_posterior_samples}, {D})"
            )
        theta_star_list.append(theta)
        mean_list.append(posterior_samples.mean(axis=0))
        std_list.append(posterior_samples.std(axis=0, ddof=1))
        samples_list.append(posterior_samples)

    theta_star = np.stack(theta_star_list, axis=0)
    means = np.stack(mean_list, axis=0)
    stds = np.stack(std_list, axis=0)
    errs = np.abs(means - theta_star) / np.clip(stds, 1e-9, None)
    point_pass = bool(errs.mean() < point_tolerance_std_units)

    # Credible-set coverage: per round, a parameter is "covered at alpha" if
    # theta_star_d is inside the central alpha-credible interval of its
    # posterior samples. Coverage across rounds should match alpha.
    coverage: dict[float, float] = {}
    coverage_pass = True
    for alpha in alphas:
        lo_q = (1 - alpha) / 2
        hi_q = 1 - lo_q
        hits = 0
        total = 0
        for r in range(n_rounds):
            lo = np.percentile(samples_list[r], 100 * lo_q, axis=0)
            hi = np.percentile(samples_list[r], 100 * hi_q, axis=0)
            hits += int(np.sum((theta_star[r] >= lo) & (theta_star[r] <= hi)))
            total += D
        frac = hits / total
        coverage[float(alpha)] = frac
        if abs(frac - alpha) > coverage_tolerance:
            coverage_pass = False

    return RecoveryReport(
        n_rounds=n_rounds,
        parameter_names=tuple(parameter_names),
        theta_star=theta_star,
        posterior_means=means,
        posterior_stds=stds,
        point_estimate_error_std_units=errs,
        credible_coverage=coverage,
        point_pass=point_pass,
        coverage_pass=coverage_pass,
        point_tolerance_std_units=point_tolerance_std_units,
        coverage_tolerance=coverage_tolerance,
    )
