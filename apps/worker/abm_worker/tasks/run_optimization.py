"""``run_optimization`` -- arq wrapper around best-mean counterfactual optim (T5.10).

Loads a fitted posterior (``posterior.parquet`` from the calibration run
dir), loads the dataset's baseline spend tensor, builds a KPI function,
and calls :func:`abm.optimization.optimise_best_mean`. Writes
``allocation.parquet`` + ``worst_case_bound.json`` under
``optimizations/{opt_id}/``.

**Worst-case bound is computed from NROY span**, not from the robust-
minimax solver -- T5.9b (minimax) is deferred. The bound reported here
is the per-NROY-theta KPI at the best-mean allocation; a later T5.9b will
replace it with the proper robust objective value.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
import pandas as pd
from abm.calibration.smm.param_space import ParamSpace
from abm.io.object_store import ObjectStore
from abm.kernel.types import Params
from abm.optimization import BestMeanConfig, BestMeanResult, optimise_best_mean
from jaxtyping import Array, Float

KPIFn = Callable[[Float[Array, "D"], Params], Float[Array, ""]]

__all__ = [
    "OptimizationRequest",
    "OptimizationResult",
    "run_optimization",
]


@dataclass(frozen=True)
class OptimizationRequest:
    optimization_id: str
    calibration_id: str
    """Directory under which ``posterior.parquet`` was written by T3.29."""
    n_alloc: int
    total_budget: float
    code_version: str
    nroy_samples_key: str | None = None
    """Optional ``nroy.parquet`` key to compute the NROY worst-case span."""


@dataclass(frozen=True)
class OptimizationResult:
    optimization_id: str
    allocation_key: str
    worst_case_bound_key: str
    manifest_key: str


def _load_posterior_samples(
    store: ObjectStore, calibration_id: str
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Read ``posterior.parquet`` and return (samples, parameter_names)."""
    key = f"calibrations/{calibration_id}/posterior.parquet"
    raw = store.get_bytes(key)
    df = pd.read_parquet(io.BytesIO(raw))
    samples = df.to_numpy(dtype=np.float64)
    names = tuple(df.columns)
    return samples, names


def _load_nroy_samples(
    store: ObjectStore, key: str
) -> np.ndarray | None:
    try:
        raw = store.get_bytes(key)
    except Exception:
        return None
    df = pd.read_parquet(io.BytesIO(raw))
    return df.to_numpy(dtype=np.float64)


def run_optimization(
    request: OptimizationRequest,
    store: ObjectStore,
    space: ParamSpace,
    kpi_fn: KPIFn,
    *,
    config: BestMeanConfig | None = None,
) -> OptimizationResult:
    """Run best-mean optimisation end-to-end against object-store artifacts.

    ``kpi_fn(alloc, params) -> scalar`` is caller-supplied so the worker
    stays KPI-agnostic -- different optimisation requests target
    different KPIs (``total_sales``, ``final_period_share(b)``, etc.).
    """
    posterior_samples, parameter_names = _load_posterior_samples(
        store, request.calibration_id
    )
    if len(parameter_names) != space.dim:
        raise ValueError(
            f"posterior parameter count {len(parameter_names)} mismatches "
            f"ParamSpace dim {space.dim}"
        )

    result: BestMeanResult = optimise_best_mean(
        kpi_fn,
        posterior_samples,
        space,
        n_alloc=request.n_alloc,
        total_budget=request.total_budget,
        config=config,
    )

    # Write allocation parquet (one row, D_alloc columns 'cell_{i}').
    allocation_df = pd.DataFrame(
        [result.allocation], columns=[f"cell_{i}" for i in range(request.n_alloc)]
    )
    alloc_key = f"optimizations/{request.optimization_id}/allocation.parquet"
    buf = _parquet_bytes(allocation_df)
    store.put_bytes(alloc_key, buf, content_type="application/x-parquet")

    # Worst-case bound: per-theta KPI at the chosen allocation over NROY.
    bound: dict[str, object] = {
        "expected_kpi": float(result.expected_kpi),
        "total_budget": float(request.total_budget),
        "n_alloc": int(request.n_alloc),
        "note": (
            "Worst-case computed from NROY span at the best-mean allocation. "
            "Full robust minimax (T5.9b) is deferred."
        ),
    }
    if request.nroy_samples_key is not None:
        nroy = _load_nroy_samples(store, request.nroy_samples_key)
        if nroy is not None and nroy.shape[0] > 0:
            alloc_jax = jnp.asarray(result.allocation)
            vals = []
            for row in nroy:
                params = space.from_unconstrained(jnp.asarray(row))
                vals.append(float(kpi_fn(alloc_jax, params)))
            arr = np.asarray(vals)
            bound["nroy_kpi_min"] = float(arr.min())
            bound["nroy_kpi_median"] = float(np.median(arr))
            bound["nroy_kpi_max"] = float(arr.max())
            bound["n_nroy_samples"] = int(arr.size)

    wcb_key = f"optimizations/{request.optimization_id}/worst_case_bound.json"
    store.put_bytes(
        wcb_key,
        json.dumps(bound, indent=2).encode("utf-8"),
        content_type="application/json",
    )

    # Manifest for reproducibility
    manifest = {
        "optimization_id": request.optimization_id,
        "calibration_id": request.calibration_id,
        "n_alloc": request.n_alloc,
        "total_budget": request.total_budget,
        "code_version": request.code_version,
        "converged": result.converged,
        "n_iter": int(result.n_iter),
        "final_expected_kpi": float(result.expected_kpi),
        "artifacts": {
            "allocation": alloc_key,
            "worst_case_bound": wcb_key,
        },
    }
    manifest_key = f"optimizations/{request.optimization_id}/manifest.json"
    store.put_bytes(
        manifest_key,
        json.dumps(manifest, indent=2).encode("utf-8"),
        content_type="application/json",
    )

    return OptimizationResult(
        optimization_id=request.optimization_id,
        allocation_key=alloc_key,
        worst_case_bound_key=wcb_key,
        manifest_key=manifest_key,
    )


def _parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()
