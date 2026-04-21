"""SNPE training and sampling via the PyTorch-based ``sbi`` package (T3.26).

This module is **torch-dependent**. It is imported only from code paths that
have installed ``abm[sbi]`` — the JAX kernel, backend, and worker core do
not touch torch at all. The long-term plan is a worker-side subprocess CLI
that shells out to here, keeping torch + JAX in separate processes. For
the first pass we keep everything in-process since the JAX kernel and the
SNPE training happen in distinct phases (simulate first, train second) and
don't fight over signals.

Pipeline
--------
    theta_train [N, D], x_train [N, M]
        -> train_snpe  (fits normalising flow)
        -> SNPEPosterior
        -> sample_posterior(posterior, x_obs, n_samples)
        -> samples [n_samples, D]

Artifacts
---------
:func:`save_posterior_pkl` pickles the full posterior object so sampling
can happen in a later process. :func:`save_samples_parquet` writes a
named-column parquet file with one row per posterior sample; those are
the downstream artifacts referenced by the plan's T3.26 exit criterion.
"""

from __future__ import annotations

import pickle
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "SNPEConfig",
    "SNPEPosterior",
    "load_posterior_pkl",
    "sample_posterior",
    "save_posterior_pkl",
    "save_samples_parquet",
    "train_snpe",
]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SNPEConfig:
    """Hyperparameters for SNPE training.

    Defaults chosen for our counterfactual ABM regime: D ~ 30 parameters,
    M ~ 100-500 moments after screening, training pairs 1000-5000 from
    HM wave output. ``hidden_features=50`` with ``num_transforms=5`` is a
    reasonable MAF/NSF default; analysts override for harder posteriors.
    """

    max_epochs: int = 500
    learning_rate: float = 5e-4
    hidden_features: int = 50
    num_transforms: int = 5
    density_estimator: str = "maf"
    """One of 'maf', 'nsf', 'mdn'. MAF for smooth unimodal posteriors,
    NSF for multimodal, MDN for cheap baselines."""
    stop_after_epochs: int = 20
    """Early-stopping patience on validation loss."""
    sample_with: str = "direct"
    """How ``sbi`` samples from the trained flow. ``'direct'`` (default) uses
    the flow and rejects samples outside the prior box — fast when the
    posterior fits inside the prior, pathological when under-trained flows
    place mass outside (0% acceptance -> effective hang). ``'mcmc'`` always
    converges and is the robust choice for small-N recovery harnesses."""


# ---------------------------------------------------------------------------
# Posterior wrapper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SNPEPosterior:
    """Thin wrapper around an ``sbi`` posterior object.

    Carries the training metadata needed to make samples interpretable
    without reaching back into the ``sbi`` internals: parameter names,
    training-time fingerprint, and the prior bounds used at train time.
    """

    posterior: Any
    """The ``sbi.inference.posteriors.base_posterior.NeuralPosterior`` instance."""
    parameter_names: tuple[str, ...]
    prior_low: np.ndarray
    prior_high: np.ndarray
    n_training_pairs: int
    config: SNPEConfig

    @property
    def dim(self) -> int:
        return len(self.parameter_names)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_snpe(
    theta_train: np.ndarray,
    x_train: np.ndarray,
    *,
    parameter_names: Sequence[str],
    prior_low: np.ndarray,
    prior_high: np.ndarray,
    config: SNPEConfig | None = None,
    show_progress: bool = False,
) -> SNPEPosterior:
    """Train a normalising-flow posterior estimator on ``(theta, x)`` pairs.

    ``theta_train`` lives in **unconstrained flat parameter space** (same
    space :class:`abm.calibration.smm.ParamSpace` produces). ``x_train``
    holds the corresponding simulated moment vectors — typically the
    output of the kernel + :func:`project_kernel_output` at each theta.

    ``prior_low`` / ``prior_high`` bound the training region. After HM,
    this is naturally the NROY box; before HM, it's the original flat
    prior range.

    .. warning::

       The bounds also drive rejection sampling inside the default
       ``sample_with='direct'`` posterior: samples from the flow that fall
       outside the box are rejected. If the learned flow places mass outside
       the prior box (common at small N_train or when the box is drawn from
       training-pool quantiles rather than the prior's natural support),
       ``posterior.sample()`` can report "0% acceptance" and hang. Either
       widen the box to cover the prior's real support (the T3.30 gate
       runner does this by sampling 4000 prior draws and taking
       [0.1%, 99.9%] quantiles with 20% padding), or switch to
       ``SNPEConfig(sample_with='mcmc')`` which always converges.
    """
    if config is None:
        config = SNPEConfig()
    if theta_train.ndim != 2:
        raise ValueError(f"theta_train must be (N, D), got {theta_train.shape}")
    if x_train.ndim != 2:
        raise ValueError(f"x_train must be (N, M), got {x_train.shape}")
    if theta_train.shape[0] != x_train.shape[0]:
        raise ValueError(
            f"theta_train and x_train must have same N: "
            f"{theta_train.shape[0]} vs {x_train.shape[0]}"
        )
    if theta_train.shape[1] != len(parameter_names):
        raise ValueError(
            f"parameter_names length {len(parameter_names)} must match "
            f"theta_train shape[1] {theta_train.shape[1]}"
        )
    if prior_low.shape != (theta_train.shape[1],) or prior_high.shape != (
        theta_train.shape[1],
    ):
        raise ValueError(
            f"prior_low/high shape mismatch: {prior_low.shape} / {prior_high.shape} "
            f"vs D={theta_train.shape[1]}"
        )

    # Imports are local so non-torch code paths never pay this cost.
    import torch
    from sbi.inference import NPE
    from sbi.neural_nets import posterior_nn
    from sbi.utils import BoxUniform

    low = torch.as_tensor(prior_low, dtype=torch.float32)
    high = torch.as_tensor(prior_high, dtype=torch.float32)
    prior = BoxUniform(low=low, high=high)

    density_estimator = posterior_nn(
        model=config.density_estimator,
        hidden_features=config.hidden_features,
        num_transforms=config.num_transforms,
    )
    npe = NPE(prior=prior, density_estimator=density_estimator)
    theta_t = torch.as_tensor(theta_train, dtype=torch.float32)
    x_t = torch.as_tensor(x_train, dtype=torch.float32)
    npe.append_simulations(theta_t, x_t).train(
        max_num_epochs=config.max_epochs,
        learning_rate=config.learning_rate,
        stop_after_epochs=config.stop_after_epochs,
        show_train_summary=show_progress,
    )
    posterior = npe.build_posterior(sample_with=config.sample_with)

    return SNPEPosterior(
        posterior=posterior,
        parameter_names=tuple(parameter_names),
        prior_low=np.asarray(prior_low, dtype=np.float64),
        prior_high=np.asarray(prior_high, dtype=np.float64),
        n_training_pairs=int(theta_train.shape[0]),
        config=config,
    )


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def sample_posterior(
    snpe: SNPEPosterior,
    x_obs: np.ndarray,
    n_samples: int,
    *,
    show_progress: bool = False,
) -> np.ndarray:
    """Draw ``n_samples`` from the posterior conditional on ``x_obs``.

    Returns an ``(n_samples, D)`` array in the same unconstrained flat
    parameter space as the training thetas. Transform back to natural
    ``Params`` via :meth:`ParamSpace.from_unconstrained` at the call site.
    """
    import torch

    if x_obs.ndim != 1:
        raise ValueError(f"x_obs must be 1-D (M,), got {x_obs.shape}")
    x_t = torch.as_tensor(x_obs, dtype=torch.float32)
    with torch.no_grad():
        samples = snpe.posterior.sample(
            (n_samples,), x=x_t, show_progress_bars=show_progress
        )
    return np.asarray(samples.detach().cpu().numpy(), dtype=np.float64)


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------


def save_posterior_pkl(snpe: SNPEPosterior, path: str | Path) -> None:
    """Pickle the full :class:`SNPEPosterior` for later sampling.

    The ``sbi`` neural network is pickled alongside the training metadata.
    Restoring in a different process requires the same ``sbi`` /
    ``torch`` major versions; we don't attempt cross-version compatibility.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(snpe, f)


def load_posterior_pkl(path: str | Path) -> SNPEPosterior:
    """Restore a :class:`SNPEPosterior` from disk."""
    with Path(path).open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, SNPEPosterior):
        raise TypeError(f"pickled object is not an SNPEPosterior: {type(obj)}")
    return obj


def save_samples_parquet(
    samples: np.ndarray,
    parameter_names: Sequence[str],
    path: str | Path,
) -> None:
    """Write posterior samples to parquet with named columns.

    One row per sample; one column per parameter, using the flat
    unconstrained names from :func:`parameter_names`.
    """
    import pandas as pd

    if samples.ndim != 2:
        raise ValueError(f"samples must be (N, D), got {samples.shape}")
    if samples.shape[1] != len(parameter_names):
        raise ValueError(
            f"samples.shape[1] ({samples.shape[1]}) != parameter_names "
            f"length ({len(parameter_names)})"
        )
    df = pd.DataFrame(samples, columns=list(parameter_names))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
