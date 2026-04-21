"""Shared kernel + KPI composition used by both optimizations and studies.

Concentrates the prologue (load dataset + config + posterior, build
ParamSpace, construct ``sim_fn``/``kpi_fn``) so worker tasks don't
duplicate it. Per-task tasks do the tail work (name their KPI, serialise,
write artifacts).
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from abm.calibration.priors import hierarchical_prior_model
from abm.calibration.priors.defaults import literature_priors
from abm.calibration.smm.param_space import ParamSpace
from abm.io.adapter import build_kernel_inputs
from abm.io.object_store import ObjectStore
from abm.kernel.kernel import run_kernel
from abm.kernel.types import KernelConfig, KernelInputs, KernelOutput, Params
from abm.studies import kpi as kpi_catalog

from .storage import load_config_bundle, load_dataset


@dataclass(frozen=True)
class CalibratedContext:
    """Everything a study / optimization needs to evaluate KPIs at a theta."""

    cfg: KernelConfig
    inputs: KernelInputs
    posterior: np.ndarray
    """Shape ``(S, D)`` in unconstrained flat space."""
    space: ParamSpace
    parameter_names: tuple[str, ...]


def load_calibrated_context(
    store: ObjectStore, dataset_id: str, config_id: str, calibration_id: str,
) -> CalibratedContext:
    """Load + compose dataset, config, and posterior samples."""
    dataset = load_dataset(store, dataset_id)
    cfg_bundle = load_config_bundle(store, config_id)
    cfg, inputs = build_kernel_inputs(dataset, cfg_bundle)

    priors = literature_priors(cfg.channel_names)
    template: Params = hierarchical_prior_model(jax.random.PRNGKey(0), cfg, priors)
    space = ParamSpace.from_template(template)

    raw = store.get_bytes(f"calibrations/{calibration_id}/posterior.parquet")
    df = pd.read_parquet(io.BytesIO(raw))
    posterior = df.to_numpy(dtype=np.float64)
    if posterior.shape[1] != space.dim:
        raise ValueError(
            f"posterior dim {posterior.shape[1]} != ParamSpace dim {space.dim}",
        )

    return CalibratedContext(
        cfg=cfg, inputs=inputs, posterior=posterior, space=space,
        parameter_names=tuple(df.columns),
    )


def make_sim_fn(
    ctx: CalibratedContext, *, key: jax.Array | None = None,
):
    """Return ``sim_fn(params) -> KernelOutput`` closed over the context."""
    k = key if key is not None else jax.random.PRNGKey(0)

    def sim_fn(params: Params) -> KernelOutput:
        return run_kernel(ctx.cfg, ctx.inputs, params, k)

    return sim_fn


def make_alloc_kpi_fn(
    ctx: CalibratedContext, kpi_name: str, *, key: jax.Array | None = None,
):
    """``kpi_fn(alloc, params) -> scalar`` with alloc shape ``(K,)``.

    Used by optimizations. Allocation is broadcast uniformly across (T, B, R).
    """
    T, B, R, K = ctx.inputs.media_spend.shape
    per_cell = 1.0 / float(T * B * R)
    reduce_kpi = named_scalar_kpi(kpi_name)
    k = key if key is not None else jax.random.PRNGKey(0)

    def kpi_fn(alloc: jax.Array, params: Params) -> jax.Array:
        if alloc.shape != (K,):
            raise ValueError(f"alloc shape {alloc.shape} != ({K},)")
        spend_tensor = jnp.broadcast_to(alloc[None, None, None, :] * per_cell, (T, B, R, K))
        new_inputs = _replace_inputs(ctx.inputs, media_spend=spend_tensor)
        out = run_kernel(ctx.cfg, new_inputs, params, k)
        return reduce_kpi(out)

    return kpi_fn


def make_x_to_scalar_kpi(
    ctx: CalibratedContext, kpi_name: str, *, key: jax.Array | None = None,
):
    """``sim_fn(x_flat) -> scalar_kpi``. Used by Sobol / Morris sensitivity.

    ``x_flat`` is a ``(D,)`` unconstrained parameter vector in the same flat
    space as ``ctx.posterior`` rows; we unflatten through the ParamSpace.
    """
    sim = make_sim_fn(ctx, key=key)
    reduce_kpi = named_scalar_kpi(kpi_name)

    def fn(x: np.ndarray) -> float:
        params = ctx.space.from_unconstrained(jnp.asarray(x))
        out = sim(params)
        return float(reduce_kpi(out))

    return fn


def named_scalar_kpi(name: str) -> Any:
    """Named scalar KPI from :mod:`abm.studies.kpi`."""
    builders = {
        "total_sales": kpi_catalog.total_sales,
        "average_awareness": lambda: kpi_catalog.average_awareness(brand=0, region=0),
        "final_period_share": lambda: kpi_catalog.final_period_share(brand=0, region=0),
        "brand_sales": lambda: kpi_catalog.brand_sales(brand=0, region=0),
    }
    if name not in builders:
        raise ValueError(
            f"unknown KPI {name!r}; supported: {sorted(builders)}",
        )
    return builders[name]()


def named_timeseries_kpi(name: str):
    """Named time-series KPI for UQ fan charts: returns a ``(T,)`` per sim."""
    def brand_sales_timeseries(out: KernelOutput) -> jax.Array:
        return out.brand_sales[:, 0, 0]

    def total_sales_timeseries(out: KernelOutput) -> jax.Array:
        return out.brand_sales.sum(axis=(1, 2))

    def awareness_timeseries(out: KernelOutput) -> jax.Array:
        return out.awareness_segment[:, 0, 0]

    builders = {
        "brand_sales": brand_sales_timeseries,
        "total_sales": total_sales_timeseries,
        "average_awareness": awareness_timeseries,
    }
    if name not in builders:
        raise ValueError(
            f"unknown timeseries KPI {name!r}; supported: {sorted(builders)}",
        )
    return builders[name]


def _replace_inputs(inputs: KernelInputs, **changes: Any) -> KernelInputs:
    where = lambda o: tuple(getattr(o, k) for k in changes)  # noqa: E731
    result: KernelInputs = eqx.tree_at(where, inputs, tuple(changes.values()))
    return result
