"""arq wrapper for ``run_optimization``.

Delegates kernel + KPI composition to :mod:`abm_worker.kpi_bridge` so the
study tasks and this task share one prologue. The pure optimisation loop
lives in :mod:`abm.optimization.best_mean`; this task supplies the
kernel-aware ``kpi_fn(alloc, params)`` and writes the manifest + artifacts.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from abm.io.object_store import ObjectStore
from abm.optimization import BestMeanConfig

from ..kpi_bridge import load_calibrated_context, make_alloc_kpi_fn
from .run_optimization import (
    OptimizationRequest,
    OptimizationResult,
    run_optimization,
)

log = logging.getLogger("abm_worker.optimization")


@dataclass(frozen=True)
class WorkerOptimizationRequest:
    optimization_id: str
    dataset_id: str
    config_id: str
    calibration_id: str
    mode: str
    kpi: str
    n_alloc: int
    total_budget: float
    n_posterior_samples: int
    max_iter: int
    nroy_samples_key: str | None
    code_version: str


def run_optimization_body(
    req: WorkerOptimizationRequest, store: ObjectStore,
) -> OptimizationResult:
    ctx = load_calibrated_context(
        store, req.dataset_id, req.config_id, req.calibration_id,
    )
    kpi_fn = make_alloc_kpi_fn(ctx, req.kpi)

    inner_req = OptimizationRequest(
        optimization_id=req.optimization_id,
        calibration_id=req.calibration_id,
        n_alloc=req.n_alloc,
        total_budget=req.total_budget,
        code_version=req.code_version,
        nroy_samples_key=req.nroy_samples_key,
    )
    config = BestMeanConfig(
        max_iter=req.max_iter, n_posterior_samples=req.n_posterior_samples,
    )
    return run_optimization(inner_req, store, ctx.space, kpi_fn, config=config)


async def run_optimization_task(ctx: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    del ctx
    from ..worker import _make_object_store  # noqa: PLC0415

    req = WorkerOptimizationRequest(
        optimization_id=payload["optimization_id"],
        dataset_id=payload["dataset_id"],
        config_id=payload["config_id"],
        calibration_id=payload["calibration_id"],
        mode=payload["mode"],
        kpi=payload["kpi"],
        n_alloc=int(payload["n_alloc"]),
        total_budget=float(payload["total_budget"]),
        n_posterior_samples=int(payload["n_posterior_samples"]),
        max_iter=int(payload["max_iter"]),
        nroy_samples_key=payload.get("nroy_samples_key"),
        code_version=payload["code_version"],
    )
    store = _make_object_store()

    try:
        result = run_optimization_body(req, store)
    except Exception as exc:  # noqa: BLE001
        log.exception("optimization %s failed", req.optimization_id)
        return {"status": "failed", "optimization_id": req.optimization_id, "error": str(exc)}

    return {
        "status": "completed",
        "optimization_id": result.optimization_id,
        "allocation_key": result.allocation_key,
        "worst_case_bound_key": result.worst_case_bound_key,
        "manifest_key": result.manifest_key,
    }
