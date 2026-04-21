"""``run_simulation`` — baseline / scenario kernel run.

Pure orchestration over :mod:`abm.io`, :mod:`abm.kernel`, and
:mod:`abm.calibration.priors`. Does not import arq at module load so it
stays testable without a Redis in the loop.

Pipeline
--------

1. Load dataset parquets from the object store -> validated :class:`DatasetFrames`.
2. Load the YAML config bundle -> :class:`ConfigBundle`.
3. Build :class:`KernelConfig` and :class:`KernelInputs` via the adapter.
4. Sample :class:`Params` from the hierarchical prior using ``seed``.
5. Run the JAX kernel.
6. Write ``brand_sales.parquet``, ``share.parquet``, and
   ``manifest.json`` under ``runs/{run_id}/``.

Progress + cancellation
-----------------------

Each step emits a :class:`abm.kernel.progress.ProgressEvent` via the
injected ``hook``; the worker wires this to Redis pubsub (T2.9). Cancel
is checked before each step via the injected ``cancel`` flag, so a user
POSTing ``/runs/{run_id}/cancel`` stops the run between stages without
killing the process.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import numpy as np
import pandas as pd
from abm.calibration.priors import hierarchical_prior_model
from abm.io.adapter import build_kernel_inputs
from abm.io.object_store import ObjectStore
from abm.kernel.kernel import run_kernel
from abm.kernel.progress import CancelFlag, ProgressEvent, ProgressHook, check_cancellation

from ..storage import (
    load_config_bundle,
    load_dataset,
    write_dataframe_parquet,
    write_json,
)

if TYPE_CHECKING:
    from abm.kernel.types import KernelOutput


@dataclass(frozen=True)
class SimulationRequest:
    run_id: str
    dataset_id: str
    config_id: str
    seed: int
    dataset_fingerprint: str
    config_fingerprint: str
    code_version: str
    scenario_id: str | None = None


@dataclass(frozen=True)
class SimulationResult:
    run_id: str
    artifacts: dict[str, str]       # logical name -> object key
    manifest_key: str


# ---------------------------------------------------------------------------
# Artifact serialisation
# ---------------------------------------------------------------------------


def _sales_to_long_df(sales: np.ndarray, brand_names: tuple[str, ...], region_names: tuple[str, ...]) -> pd.DataFrame:
    """Convert a ``[T B R]`` array into long-format (period, brand, region, sales)."""
    T, B, R = sales.shape
    rows = [
        {
            "period": int(t),
            "brand": brand_names[b],
            "region": region_names[r],
            "value": float(sales[t, b, r]),
        }
        for t in range(T)
        for b in range(B)
        for r in range(R)
    ]
    return pd.DataFrame(rows)


def _serialise_outputs(
    store: ObjectStore,
    run_id: str,
    out: "KernelOutput",
    brand_names: tuple[str, ...],
    region_names: tuple[str, ...],
) -> dict[str, str]:
    """Write canonical artifacts and return ``{logical_name: object_key}``."""
    prefix = f"runs/{run_id}/"

    sales_df = _sales_to_long_df(np.asarray(out.brand_sales), brand_names, region_names)
    share_df = _sales_to_long_df(np.asarray(out.share), brand_names, region_names)
    awareness_df = _sales_to_long_df(
        np.asarray(out.awareness_segment), brand_names, region_names
    )

    artifacts: dict[str, str] = {}
    for name, df in (
        ("brand_sales", sales_df),
        ("share", share_df),
        ("awareness", awareness_df),
    ):
        key = f"{prefix}{name}.parquet"
        write_dataframe_parquet(store, key, df)
        artifacts[name] = key
    return artifacts


# ---------------------------------------------------------------------------
# Top-level task body
# ---------------------------------------------------------------------------


def run_simulation(
    *,
    request: SimulationRequest,
    store: ObjectStore,
    hook: ProgressHook | None = None,
    cancel: CancelFlag | None = None,
) -> SimulationResult:
    """Execute a baseline simulation end-to-end; return the manifest key."""

    def emit(phase: str, iteration: int, total: int) -> None:
        if hook is not None:
            hook(ProgressEvent(phase=phase, iteration=iteration, total=total))

    # 1. Load dataset
    check_cancellation(cancel)
    emit("load_dataset", 0, 5)
    ds = load_dataset(store, request.dataset_id)

    # 2. Load config bundle
    check_cancellation(cancel)
    emit("load_config", 1, 5)
    bundle = load_config_bundle(store, request.config_id)

    # 3. Build kernel inputs
    check_cancellation(cancel)
    emit("build_inputs", 2, 5)
    cfg, inputs = build_kernel_inputs(frames=ds.frames, bundle=bundle)

    # 4. Sample params from the hierarchical prior
    check_cancellation(cancel)
    emit("sample_params", 3, 5)
    key = jax.random.PRNGKey(request.seed)
    key_prior, key_kernel = jax.random.split(key, 2)
    params = hierarchical_prior_model(key_prior, cfg, bundle.priors)

    # 5. Run the kernel
    check_cancellation(cancel)
    emit("run_kernel", 4, 5)
    out = run_kernel(cfg, inputs, params, key_kernel)
    out.brand_sales.block_until_ready()

    # 6. Serialise outputs + manifest
    check_cancellation(cancel)
    artifacts = _serialise_outputs(store, request.run_id, out, cfg.brand_names, cfg.region_names)
    manifest = {
        "run_id": request.run_id,
        "dataset_id": request.dataset_id,
        "config_id": request.config_id,
        "scenario_id": request.scenario_id,
        "seed": request.seed,
        "code_version": request.code_version,
        "dataset_fingerprint": request.dataset_fingerprint,
        "config_fingerprint": request.config_fingerprint,
        "artifacts": artifacts,
        "kernel_variant": "default",
    }
    manifest_key = f"runs/{request.run_id}/manifest.json"
    write_json(store, manifest_key, manifest)

    emit("complete", 5, 5)
    return SimulationResult(run_id=request.run_id, artifacts=artifacts, manifest_key=manifest_key)


__all__ = [
    "SimulationRequest",
    "SimulationResult",
    "run_simulation",
]
