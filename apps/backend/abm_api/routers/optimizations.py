"""``/optimizations`` router.

POST accepts an ``OptimizationSubmit``, persists a metadata row, and enqueues
``run_optimization_task`` on arq. The worker task loads the posterior from
``calibrations/{cal_id}/posterior.parquet``, builds a KPI function, calls
:func:`abm.optimization.optimise_best_mean`, and writes
``optimizations/{opt_id}/{allocation.parquet,worst_case_bound.json,
manifest.json}`` back to the object store.

Preconditions: the referenced dataset and config must exist, and the
``calibration_id`` must already have a ``posterior.parquet`` in the store.
The frontend links "Calibrations" first for a reason -- this endpoint is
real, but the upstream calibration pipeline writes its own manifests in
future sessions.

Robust minimax mode is accepted for API stability but currently resolves
to best-mean (T5.9b deferred). The `OptimizationInfo` response surfaces the
mode so a later worker can switch without breaking clients.
"""

from __future__ import annotations

from datetime import UTC, datetime

import yaml
from abm.io.object_store import ObjectStore
from fastapi import Response
from abm_contracts import (
    OptimizationInfo,
    OptimizationSubmit,
    OptimizationSubmitResponse,
    OptimizationSummary,
)
from arq.connections import RedisSettings, create_pool
from fastapi import APIRouter, HTTPException, status

from ..deps.stores import MetadataDep, ObjectStoreDep, SettingsDep
from ..metadata import OptimizationRecord

router = APIRouter(prefix="/optimizations", tags=["optimizations"])


def _manifest_key(opt_id: str) -> str:
    return f"optimizations/{opt_id}/manifest.json"


def _allocation_key(opt_id: str) -> str:
    return f"optimizations/{opt_id}/allocation.parquet"


def _worst_case_key(opt_id: str) -> str:
    return f"optimizations/{opt_id}/worst_case_bound.json"


def _posterior_key(calibration_id: str) -> str:
    return f"calibrations/{calibration_id}/posterior.parquet"


def _n_channels_from_config(store: ObjectStore, config_id: str, files: list[dict[str, object]]) -> int | None:
    """Parse ``channels.yaml`` to derive the number of channels K.

    The allocation vector geometry in the MVP worker is ``(K,)``; we reject
    ``n_alloc != K`` at submit time so the job doesn't fail at first step.
    Returns None if channels.yaml isn't present (caller decides how to fail).
    """
    for f in files:
        if f.get("filename") == "channels.yaml":
            key = str(f["object_key"])
            try:
                doc = yaml.safe_load(store.get_bytes(key))
            except Exception:
                return None
            names = doc.get("names") if isinstance(doc, dict) else None
            if isinstance(names, list):
                return len(names)
    return None


def _record_to_info(rec: OptimizationRecord) -> OptimizationInfo:
    return OptimizationInfo(
        optimization_id=rec.optimization_id,
        dataset_id=rec.dataset_id,
        config_id=rec.config_id,
        calibration_id=rec.calibration_id,
        mode=rec.mode,  # type: ignore[arg-type]
        kpi=rec.kpi,
        n_alloc=rec.n_alloc,
        total_budget=rec.total_budget,
        status=rec.status,  # type: ignore[arg-type]
        created_at=rec.created_at,
        completed_at=rec.completed_at,
        error=rec.error,
        manifest_key=rec.manifest_key,
        allocation_key=rec.allocation_key,
        worst_case_bound_key=rec.worst_case_bound_key,
    )


@router.post("", response_model=OptimizationSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
async def submit_optimization(
    body: OptimizationSubmit,
    settings: SettingsDep,
    store: ObjectStoreDep,
    metadata: MetadataDep,
) -> OptimizationSubmitResponse:
    if metadata.get_dataset(body.dataset_id) is None:
        raise HTTPException(status_code=404, detail=f"dataset {body.dataset_id!r} not found")
    cfg_rec = metadata.get_config(body.config_id)
    if cfg_rec is None:
        raise HTTPException(status_code=404, detail=f"config {body.config_id!r} not found")
    # MVP allocation geometry: one budget entry per channel. Anything else will
    # fail at the first optimizer step in the worker -- reject up front.
    n_channels = _n_channels_from_config(store, body.config_id, cfg_rec.files)
    if n_channels is not None and body.n_alloc != n_channels:
        raise HTTPException(
            status_code=422,
            detail=(
                f"n_alloc ({body.n_alloc}) must equal n_channels ({n_channels}) for the MVP "
                "per-channel allocation geometry. See `_build_kpi_fn` in the worker."
            ),
        )
    if not store.exists(_posterior_key(body.calibration_id)):
        raise HTTPException(
            status_code=404,
            detail=(
                f"calibration {body.calibration_id!r} has no posterior.parquet in the "
                "object store -- run a calibration first"
            ),
        )

    existing = metadata.get_optimization(body.optimization_id)
    if existing is not None and existing.status == "completed":
        return OptimizationSubmitResponse(
            optimization_id=body.optimization_id, status="completed", deduplicated=True,
        )

    rec = OptimizationRecord(
        optimization_id=body.optimization_id,
        dataset_id=body.dataset_id,
        config_id=body.config_id,
        calibration_id=body.calibration_id,
        mode=body.mode,
        kpi=body.kpi,
        n_alloc=body.n_alloc,
        total_budget=body.total_budget,
        status="queued",
        created_at=datetime.now(UTC),
        completed_at=None,
        error=None,
        manifest_key=None,
        allocation_key=None,
        worst_case_bound_key=None,
    )
    metadata.upsert_optimization(rec)

    pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    try:
        await pool.enqueue_job(
            "run_optimization_task",
            {
                "optimization_id": body.optimization_id,
                "dataset_id": body.dataset_id,
                "config_id": body.config_id,
                "calibration_id": body.calibration_id,
                "mode": body.mode,
                "kpi": body.kpi,
                "n_alloc": body.n_alloc,
                "total_budget": body.total_budget,
                "n_posterior_samples": body.n_posterior_samples,
                "max_iter": body.max_iter,
                "nroy_samples_key": body.nroy_samples_key,
                "code_version": settings.code_version or "unknown",
            },
            _job_id=body.optimization_id,
        )
    finally:
        await pool.close()

    return OptimizationSubmitResponse(
        optimization_id=body.optimization_id, status="queued", deduplicated=False,
    )


@router.get("", response_model=list[OptimizationSummary])
def list_optimizations(
    metadata: MetadataDep, limit: int = 50, offset: int = 0,
) -> list[OptimizationSummary]:
    recs = metadata.list_optimizations(limit=limit, offset=offset)
    return [
        OptimizationSummary(
            optimization_id=r.optimization_id,
            calibration_id=r.calibration_id,
            mode=r.mode,  # type: ignore[arg-type]
            status=r.status,  # type: ignore[arg-type]
            created_at=r.created_at,
        )
        for r in recs
    ]


@router.get("/{optimization_id}", response_model=OptimizationInfo)
def get_optimization(
    optimization_id: str, metadata: MetadataDep, store: ObjectStoreDep,
) -> OptimizationInfo:
    rec = metadata.get_optimization(optimization_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"optimization {optimization_id!r} not found")
    # Manifest-written-but-DB-not-updated reconciliation, matching runs.py.
    if rec.status in ("queued", "running") and store.exists(_manifest_key(optimization_id)):
        metadata.update_optimization_status(
            optimization_id,
            status="completed",
            manifest_key=_manifest_key(optimization_id),
            allocation_key=_allocation_key(optimization_id),
            worst_case_bound_key=_worst_case_key(optimization_id),
        )
        rec = metadata.get_optimization(optimization_id) or rec
    return _record_to_info(rec)


_ARTIFACT_KEY_FNS = {
    "allocation.parquet": _allocation_key,
    "worst_case_bound.json": _worst_case_key,
    "manifest.json": _manifest_key,
}

_CONTENT_TYPES = {
    "allocation.parquet": "application/x-parquet",
    "worst_case_bound.json": "application/json",
    "manifest.json": "application/json",
}


@router.get("/{optimization_id}/artifacts/{artifact_name}")
def get_optimization_artifact(
    optimization_id: str, artifact_name: str,
    metadata: MetadataDep, store: ObjectStoreDep,
) -> Response:
    """Stream bytes of a named optimization artifact. Mirrors the run
    artifact endpoint: client-side decodes parquet/JSON."""
    if metadata.get_optimization(optimization_id) is None:
        raise HTTPException(
            status_code=404, detail=f"optimization {optimization_id!r} not found",
        )
    key_fn = _ARTIFACT_KEY_FNS.get(artifact_name)
    if key_fn is None:
        raise HTTPException(
            status_code=404,
            detail=f"unknown artifact {artifact_name!r}; known: {sorted(_ARTIFACT_KEY_FNS)}",
        )
    key = key_fn(optimization_id)
    if not store.exists(key):
        raise HTTPException(
            status_code=410,
            detail=f"artifact {artifact_name!r} not yet written for {optimization_id!r}",
        )
    return Response(
        content=store.get_bytes(key),
        media_type=_CONTENT_TYPES[artifact_name],
        headers={"Content-Disposition": f'inline; filename="{artifact_name}"'},
    )


__all__ = ["router"]
