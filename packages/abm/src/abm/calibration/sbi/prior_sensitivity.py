"""Prior-sensitivity study (T3.32).

For each sloppy direction (T3.20), refit the posterior under at least two
alternative prior specifications and report, per parameter, the fraction
of the posterior's movement that can be attributed to the prior choice:

    prior_driven_share[d] = range(posterior_mean_d across priors) / posterior_std_d

A value near 0 means the data pins ``theta_d`` irrespective of prior choice
(well-identified). A value near 1 means the posterior is following the
prior rather than the data (the data doesn't constrain ``theta_d``).

Implementation
--------------
* Takes an existing SNPE training pipeline as a callable
  ``refit_fn(low, high) -> SNPEPosterior`` so this module stays agnostic
  to how the caller runs training.
* Computes ``prior_driven_share`` over an observation ``x_obs`` supplied
  by the caller.
* Returns a per-parameter structured report that the UI renders on the
  calibration card next to the sloppy-direction output.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from abm.calibration.sbi.train import SNPEPosterior, sample_posterior

__all__ = ["PriorSensitivityReport", "run_prior_sensitivity"]

RefitFn = Callable[[np.ndarray, np.ndarray], SNPEPosterior]


@dataclass(frozen=True)
class PriorSensitivityReport:
    parameter_names: tuple[str, ...]
    posterior_means: np.ndarray
    """Shape ``(n_priors, D)``: posterior mean under each prior spec."""
    posterior_stds: np.ndarray
    """Shape ``(n_priors, D)``."""
    prior_driven_share: np.ndarray
    """Shape ``(D,)``. 0 -> data-driven; 1 -> prior-driven."""
    prior_labels: tuple[str, ...]


def run_prior_sensitivity(
    refit_fn: RefitFn,
    x_obs: np.ndarray,
    prior_specs: Sequence[tuple[str, np.ndarray, np.ndarray]],
    *,
    n_posterior_samples: int = 500,
) -> PriorSensitivityReport:
    """Refit under each prior spec and compute ``prior_driven_share``.

    ``prior_specs`` is a list of ``(label, low, high)`` triples; the
    default call site is three specs: the nominal, a tightened, and a
    loosened version along each sloppy direction.
    """
    if len(prior_specs) < 2:
        raise ValueError("prior_sensitivity requires >= 2 prior specs")

    means: list[np.ndarray] = []
    stds: list[np.ndarray] = []
    labels: list[str] = []
    names: tuple[str, ...] | None = None

    for label, low, high in prior_specs:
        posterior = refit_fn(np.asarray(low), np.asarray(high))
        samples = sample_posterior(posterior, x_obs, n_samples=n_posterior_samples)
        means.append(samples.mean(axis=0))
        stds.append(samples.std(axis=0, ddof=1))
        labels.append(label)
        if names is None:
            names = posterior.parameter_names

    assert names is not None
    M = np.stack(means, axis=0)
    S = np.stack(stds, axis=0)
    # Prior-driven share: range of posterior means across priors, divided by
    # the median posterior std (so we compare movement to uncertainty).
    range_means = M.max(axis=0) - M.min(axis=0)
    median_std = np.median(S, axis=0)
    prior_driven = range_means / np.clip(median_std, 1e-12, None)
    return PriorSensitivityReport(
        parameter_names=names,
        posterior_means=M,
        posterior_stds=S,
        prior_driven_share=prior_driven,
        prior_labels=tuple(labels),
    )
