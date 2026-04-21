"""UQ fan-chart generator (T5.4).

Monte Carlo over posterior samples + (optionally) NROY samples to
produce a per-period fan chart for one or more KPIs. Outputs 5 / 50 / 95
percentiles at each time point from the posterior-predictive
distribution; when NROY samples are supplied, their per-period span is
overlaid separately so the UI can show both bands.

Design
------
* Input: posterior samples (flat unconstrained), optional NROY samples,
  a ``sim_fn`` from Params to ``KernelOutput``, and a list of KPI
  selectors that extract a time series from ``KernelOutput``.
* Output: :class:`FanChart` with percentile arrays per KPI.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from abm.calibration.smm.param_space import ParamSpace
from abm.kernel.types import KernelOutput, Params

__all__ = ["FanChart", "uq_fan_chart"]


# Time-series KPI: extracts a ``(T,)`` vector from a kernel output.
TimeSeriesKPI = Callable[[KernelOutput], Float[Array, "T"]]


@dataclass(frozen=True)
class FanChart:
    """Per-KPI percentiles + optional NROY span."""

    kpi_names: tuple[str, ...]
    percentiles: tuple[int, ...]
    """Percentile levels (e.g. (5, 50, 95))."""
    posterior_bands: dict[str, np.ndarray]
    """Per-KPI ``(n_percentiles, T)`` percentile array."""
    nroy_min: dict[str, np.ndarray] | None = None
    """Per-KPI per-period min across NROY. ``None`` if NROY not supplied."""
    nroy_max: dict[str, np.ndarray] | None = None
    """Per-KPI per-period max across NROY."""
    n_posterior_samples: int = 0
    n_nroy_samples: int = 0


def uq_fan_chart(
    posterior_samples_flat: np.ndarray,
    sim_fn: Callable[[Params], KernelOutput],
    space: ParamSpace,
    kpis: dict[str, TimeSeriesKPI],
    *,
    nroy_samples_flat: np.ndarray | None = None,
    percentiles: Sequence[int] = (5, 50, 95),
    max_posterior_samples: int = 200,
    max_nroy_samples: int = 200,
) -> FanChart:
    """Build a fan chart from posterior (+ optional NROY) samples.

    ``kpis`` is a dict of named time-series KPI callables -- each returns
    a ``(T,)`` array. Using time-series here (not scalar KPIs) because
    fan charts inherently want a time axis.
    """
    flat = np.asarray(posterior_samples_flat)
    if flat.ndim != 2:
        raise ValueError(f"posterior_samples_flat must be (S, D), got {flat.shape}")

    n_post = min(flat.shape[0], max_posterior_samples)
    post_series: dict[str, list[np.ndarray]] = {name: [] for name in kpis}
    for row in flat[:n_post]:
        params = space.from_unconstrained(jnp.asarray(row))
        out = sim_fn(params)
        for name, kpi_fn in kpis.items():
            post_series[name].append(np.asarray(kpi_fn(out)))

    perc = tuple(int(p) for p in percentiles)
    posterior_bands: dict[str, np.ndarray] = {}
    for name, series_list in post_series.items():
        stacked = np.stack(series_list, axis=0)  # (n_post, T)
        posterior_bands[name] = np.stack(
            [np.percentile(stacked, p, axis=0) for p in perc], axis=0
        )

    nroy_min: dict[str, np.ndarray] | None = None
    nroy_max: dict[str, np.ndarray] | None = None
    n_nroy = 0
    if nroy_samples_flat is not None and nroy_samples_flat.size > 0:
        nroy_flat = np.asarray(nroy_samples_flat)
        n_nroy = min(nroy_flat.shape[0], max_nroy_samples)
        nroy_series: dict[str, list[np.ndarray]] = {name: [] for name in kpis}
        for row in nroy_flat[:n_nroy]:
            params = space.from_unconstrained(jnp.asarray(row))
            out = sim_fn(params)
            for name, kpi_fn in kpis.items():
                nroy_series[name].append(np.asarray(kpi_fn(out)))
        nroy_min = {}
        nroy_max = {}
        for name, series_list in nroy_series.items():
            stacked = np.stack(series_list, axis=0)
            nroy_min[name] = stacked.min(axis=0)
            nroy_max[name] = stacked.max(axis=0)

    return FanChart(
        kpi_names=tuple(kpis.keys()),
        percentiles=perc,
        posterior_bands=posterior_bands,
        nroy_min=nroy_min,
        nroy_max=nroy_max,
        n_posterior_samples=n_post,
        n_nroy_samples=n_nroy,
    )
