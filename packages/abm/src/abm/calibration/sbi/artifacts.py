"""Posterior artifact writer (T3.29).

Consolidates the outputs of the HM -> SBI -> HMC pipeline into a single
manifest the UI and downstream reporting can consume. The artifact layout:

    <run_dir>/
        posterior.parquet       posterior samples, one row per draw
        posterior_manifest.json diagnostics: credible intervals, ESS, R^,
                                provenance (which training set, config hash)

What lives where
----------------
* **posterior.parquet** — (n_samples, D) with parameter-named columns,
  matching :func:`parameter_names(space)`. Samples live in unconstrained
  flat space; callers apply :meth:`ParamSpace.from_unconstrained` on read.
* **posterior_manifest.json** — per-parameter summary + global metadata.
  Plain JSON so humans and the frontend can parse it without pyarrow.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "ParameterSummary",
    "PosteriorManifest",
    "effective_sample_size",
    "gelman_rubin_rhat",
    "summarise_posterior",
    "write_posterior_artifacts",
]


@dataclass(frozen=True)
class ParameterSummary:
    name: str
    mean: float
    std: float
    q05: float
    q50: float
    q95: float
    ess: float
    """Effective sample size per chain-like sequence of samples."""


@dataclass(frozen=True)
class PosteriorManifest:
    n_samples: int
    dim: int
    parameter_names: tuple[str, ...]
    summaries: tuple[ParameterSummary, ...]
    rhat: tuple[float, ...] | None
    """Gelman-Rubin R-hat per parameter. ``None`` when only one chain present."""
    source: str
    """Free-form provenance label: 'sbi', 'hmc', 'hmc_nested_in_sbi', etc."""
    training_n_pairs: int | None = None
    extra: dict[str, object] | None = None


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def effective_sample_size(samples: np.ndarray) -> float:
    """Approximate autocorrelation-based ESS for a single 1-D chain.

    Uses the initial-positive-sequence estimator (Geyer). For draws that
    are nearly i.i.d. (SBI posterior samples) this approaches ``n``; for
    autocorrelated draws (HMC) it reports the effective count.
    """
    x = np.asarray(samples, dtype=np.float64)
    n = x.shape[0]
    if n < 4:
        return float(n)
    x = x - x.mean()
    var = float(np.var(x, ddof=0))
    if var == 0:
        return float(n)
    # Autocorrelation via FFT
    f = np.fft.rfft(x, n=2 * n)
    acf_full = np.fft.irfft(f * np.conj(f))[:n].real
    acf = acf_full / acf_full[0]
    # Initial positive sequence: sum pairs (rho_{2t} + rho_{2t+1}) until negative
    total = 0.0
    for t in range(1, n // 2):
        pair = acf[2 * t - 1] + acf[2 * t]
        if pair <= 0:
            break
        total += pair
    tau = 1.0 + 2.0 * total
    return float(n / max(tau, 1.0))


def gelman_rubin_rhat(chains: np.ndarray) -> np.ndarray:
    """Gelman-Rubin potential scale reduction ``R-hat`` per dimension.

    ``chains`` has shape ``(C, N, D)`` with ``C >= 2``. Returns a length-D
    array; values near 1.0 indicate chain convergence. ``> 1.05`` is the
    usual flag for "run more warmup / check for multimodality".
    """
    if chains.ndim != 3:
        raise ValueError(f"chains must be (C, N, D), got {chains.shape}")
    C, N, _D = chains.shape
    if C < 2:
        raise ValueError("R-hat requires at least 2 chains")
    chain_means = chains.mean(axis=1)  # (C, D)
    chain_vars = chains.var(axis=1, ddof=1)  # (C, D)
    B = N * np.var(chain_means, axis=0, ddof=1)  # (D,)
    W = chain_vars.mean(axis=0)  # (D,)
    var_hat = (N - 1) / N * W + B / N
    # Guard against W == 0 (degenerate chains)
    W_safe = np.where(W > 0, W, 1.0)
    rhat: np.ndarray = np.sqrt(var_hat / W_safe).astype(np.float64)
    return rhat


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def summarise_posterior(
    samples: np.ndarray,
    parameter_names: Sequence[str],
) -> tuple[ParameterSummary, ...]:
    """Per-parameter mean / std / 5-50-95 percentiles / ESS."""
    if samples.ndim != 2:
        raise ValueError(f"samples must be (N, D), got {samples.shape}")
    if samples.shape[1] != len(parameter_names):
        raise ValueError(
            f"samples.shape[1] ({samples.shape[1]}) != len(parameter_names) "
            f"({len(parameter_names)})"
        )
    out: list[ParameterSummary] = []
    for d, name in enumerate(parameter_names):
        col = samples[:, d]
        q5, q50, q95 = np.percentile(col, [5, 50, 95])
        out.append(
            ParameterSummary(
                name=name,
                mean=float(col.mean()),
                std=float(col.std(ddof=1)) if col.size > 1 else 0.0,
                q05=float(q5),
                q50=float(q50),
                q95=float(q95),
                ess=effective_sample_size(col),
            )
        )
    return tuple(out)


# ---------------------------------------------------------------------------
# Artifact writing
# ---------------------------------------------------------------------------


def write_posterior_artifacts(
    samples: np.ndarray,
    parameter_names: Sequence[str],
    run_dir: str | Path,
    *,
    source: str,
    chains: np.ndarray | None = None,
    training_n_pairs: int | None = None,
    extra: dict[str, object] | None = None,
) -> PosteriorManifest:
    """Write ``posterior.parquet`` + ``posterior_manifest.json``.

    When ``chains`` is supplied (shape ``(C, N, D)``), R-hat is computed
    across chains in addition to the flat summaries. ``samples`` is the
    flat pool across chains used for the parquet export and per-param
    summaries.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(samples, columns=list(parameter_names)).to_parquet(
        run_dir / "posterior.parquet", index=False
    )

    summaries = summarise_posterior(samples, parameter_names)
    rhat = None
    if chains is not None:
        rhat_arr = gelman_rubin_rhat(chains)
        rhat = tuple(float(v) for v in rhat_arr)

    manifest = PosteriorManifest(
        n_samples=int(samples.shape[0]),
        dim=int(samples.shape[1]),
        parameter_names=tuple(parameter_names),
        summaries=summaries,
        rhat=rhat,
        source=source,
        training_n_pairs=training_n_pairs,
        extra=extra,
    )

    # Hand-roll JSON so dataclass serialisation stays obvious.
    payload = {
        "n_samples": manifest.n_samples,
        "dim": manifest.dim,
        "parameter_names": list(manifest.parameter_names),
        "summaries": [
            {
                "name": s.name, "mean": s.mean, "std": s.std,
                "q05": s.q05, "q50": s.q50, "q95": s.q95, "ess": s.ess,
            }
            for s in manifest.summaries
        ],
        "rhat": list(manifest.rhat) if manifest.rhat is not None else None,
        "source": manifest.source,
        "training_n_pairs": manifest.training_n_pairs,
        "extra": manifest.extra,
    }
    with (run_dir / "posterior_manifest.json").open("w") as f:
        json.dump(payload, f, indent=2, default=_json_default)

    return manifest


def _json_default(obj: object) -> object:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, float) and math.isnan(obj):
        return None
    raise TypeError(f"not JSON serialisable: {type(obj)}")
