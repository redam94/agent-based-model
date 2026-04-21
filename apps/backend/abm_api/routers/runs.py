"""``/runs`` router: submit, status, list, cancel.

* ``POST /runs`` computes a content-addressed ``run_id`` from
  ``(dataset_id, config_id, scenario_id, seed, code_version)``. If the
  manifest already exists in the object store, returns the existing
  record (idempotent short-circuit, T2.13). Otherwise registers the run
  in metadata + enqueues it via arq.
* ``GET /runs/{id}`` returns DB status + the on-disk manifest if
  present.
* ``GET /runs`` lists recent runs with pagination.
* ``POST /runs/{id}/cancel`` sets ``cancel:{run_id}=1`` in Redis. The
  worker polls this between stages (T2.11).
* ``GET /runs/{id}/events`` SSE is wired in T2.10.
"""

from __future__ import annotations

import json
from typing import Any

from abm.io.object_store import ObjectStore
from abm_contracts import (
    CancelResponse,
    RunInfo,
    RunManifest,
    RunStatus,
    RunSubmit,
    RunSubmitResponse,
    RunSummary,
)
from arq.connections import RedisSettings, create_pool
from fastapi import APIRouter, HTTPException, Response, status
from redis.asyncio import Redis

from ..deps.stores import MetadataDep, ObjectStoreDep, SettingsDep
from ..metadata import MetadataStore, RunRecord
from ..runid import make_run_id, resolve_code_version

router = APIRouter(prefix="/runs", tags=["runs"])


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _manifest_key(run_id: str) -> str:
    return f"runs/{run_id}/manifest.json"


def _fetch_manifest(store: ObjectStore, run_id: str) -> RunManifest | None:
    key = _manifest_key(run_id)
    if not store.exists(key):
        return None
    try:
        return RunManifest.model_validate_json(store.get_bytes(key))
    except Exception:
        return None


def _record_to_info(rec: RunRecord, manifest: RunManifest | None) -> RunInfo:
    return RunInfo(
        run_id=rec.run_id,
        dataset_id=rec.dataset_id,
        config_id=rec.config_id,
        scenario_id=rec.scenario_id,
        seed=rec.seed,
        status=rec.status,
        created_at=rec.created_at,
        completed_at=rec.completed_at,
        error=rec.error,
        manifest=manifest,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("", response_model=RunSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
async def submit_run(
    body: RunSubmit,
    settings: SettingsDep,
    store: ObjectStoreDep,
    metadata: MetadataDep,
) -> RunSubmitResponse:
    """Enqueue a baseline simulation (or return an existing run, idempotently)."""

    # Validate referenced dataset + config exist.
    ds = metadata.get_dataset(body.dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"dataset {body.dataset_id!r} not found")
    cfg = metadata.get_config(body.config_id)
    if cfg is None:
        raise HTTPException(status_code=404, detail=f"config {body.config_id!r} not found")

    code_version = settings.code_version or resolve_code_version()
    run_id = make_run_id(
        dataset_fingerprint=ds.fingerprint,
        config_fingerprint=cfg.fingerprint,
        seed=body.seed,
        scenario_id=body.scenario_id,
        code_version=code_version,
    )

    # Idempotency: if the same run already produced a manifest, don't redo work.
    existing = metadata.get_run(run_id)
    if existing is not None and existing.status == "completed":
        return RunSubmitResponse(run_id=run_id, status="completed", deduplicated=True)
    if _fetch_manifest(store, run_id) is not None:
        # The manifest exists but the DB missed the completion (e.g., api restart
        # after worker wrote). Sync DB and short-circuit.
        metadata.update_run_status(run_id, status="completed", manifest_key=_manifest_key(run_id))
        return RunSubmitResponse(run_id=run_id, status="completed", deduplicated=True)

    metadata.upsert_run(
        run_id=run_id,
        dataset_id=body.dataset_id,
        config_id=body.config_id,
        scenario_id=body.scenario_id,
        seed=body.seed,
        status="queued",
    )

    # Enqueue on arq. The worker picks up ``run_simulation_task`` (registered
    # in abm_worker.worker.WorkerSettings in T2.7).
    pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    try:
        await pool.enqueue_job(
            "run_simulation_task",
            {
                "run_id": run_id,
                "dataset_id": body.dataset_id,
                "config_id": body.config_id,
                "scenario_id": body.scenario_id,
                "seed": body.seed,
                "dataset_fingerprint": ds.fingerprint,
                "config_fingerprint": cfg.fingerprint,
                "code_version": code_version,
            },
            _job_id=run_id,                    # arq dedupes on _job_id
        )
    finally:
        await pool.close()

    return RunSubmitResponse(run_id=run_id, status="queued", deduplicated=False)


@router.get("", response_model=list[RunSummary])
def list_runs(
    metadata: MetadataDep,
    limit: int = 50,
    offset: int = 0,
) -> list[RunSummary]:
    recs = metadata.list_runs(limit=limit, offset=offset)
    return [
        RunSummary(
            run_id=r.run_id,
            status=r.status,
            dataset_id=r.dataset_id,
            config_id=r.config_id,
            created_at=r.created_at,
        )
        for r in recs
    ]


@router.get("/{run_id}", response_model=RunInfo)
def get_run(
    run_id: str,
    metadata: MetadataDep,
    store: ObjectStoreDep,
) -> RunInfo:
    rec = metadata.get_run(run_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"run {run_id!r} not found")
    # Reconcile DB with S3 reality: the worker writes a manifest on success
    # but does not touch the DB. If we still think we're queued/running but
    # the manifest is on disk, flip the status now.
    manifest: RunManifest | None = None
    if rec.status in ("queued", "running"):
        manifest = _fetch_manifest(store, run_id)
        if manifest is not None:
            metadata.update_run_status(
                run_id, status="completed", manifest_key=_manifest_key(run_id)
            )
            rec = metadata.get_run(run_id) or rec
    elif rec.status == "completed":
        manifest = _fetch_manifest(store, run_id)
    return _record_to_info(rec, manifest)


_CONTENT_TYPE_BY_SUFFIX = {
    ".parquet": "application/x-parquet",
    ".json": "application/json",
    ".csv": "text/csv",
}


def _guess_content_type(name: str) -> str:
    for suffix, ctype in _CONTENT_TYPE_BY_SUFFIX.items():
        if name.endswith(suffix):
            return ctype
    return "application/octet-stream"


@router.get("/{run_id}/artifacts")
def list_artifacts(
    run_id: str,
    metadata: MetadataDep,
    store: ObjectStoreDep,
) -> dict[str, str]:
    """Return the ``{logical_name: object_key}`` map from the run manifest.

    The manifest is authoritative -- listing object-store keys under
    ``runs/{id}/`` would also surface intermediates, but artifacts declared
    in the manifest are the contract the run publishes.
    """
    rec = metadata.get_run(run_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"run {run_id!r} not found")
    manifest = _fetch_manifest(store, run_id)
    if manifest is None:
        raise HTTPException(status_code=404, detail=f"manifest not present for run {run_id!r}")
    return manifest.artifacts


@router.get("/{run_id}/artifacts/{artifact_name}")
def get_artifact(
    run_id: str,
    artifact_name: str,
    metadata: MetadataDep,
    store: ObjectStoreDep,
) -> Response:
    """Stream bytes of a named artifact. Client-side decodes parquet/JSON/CSV.

    Looks up the artifact's object key via the run manifest so the HTTP path
    is decoupled from storage layout. ``artifact_name`` must match a key in
    ``manifest.artifacts`` -- arbitrary store keys are not fetchable here.
    """
    rec = metadata.get_run(run_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"run {run_id!r} not found")
    manifest = _fetch_manifest(store, run_id)
    if manifest is None:
        raise HTTPException(status_code=404, detail=f"manifest not present for run {run_id!r}")
    object_key = manifest.artifacts.get(artifact_name)
    if object_key is None:
        raise HTTPException(
            status_code=404,
            detail=f"artifact {artifact_name!r} not in manifest (have: {sorted(manifest.artifacts)})",
        )
    if not store.exists(object_key):
        raise HTTPException(
            status_code=410,
            detail=f"artifact {artifact_name!r} referenced by manifest but missing from store",
        )
    data = store.get_bytes(object_key)
    ctype = _guess_content_type(object_key)
    return Response(
        content=data,
        media_type=ctype,
        headers={"Content-Disposition": f'inline; filename="{artifact_name}"'},
    )


@router.post("/{run_id}/cancel", response_model=CancelResponse)
async def cancel_run(
    run_id: str,
    settings: SettingsDep,
    metadata: MetadataDep,
) -> CancelResponse:
    rec = metadata.get_run(run_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"run {run_id!r} not found")
    # Set the cancel flag with a long TTL so a slow worker still sees it.
    redis: Redis = Redis.from_url(settings.redis_url)
    try:
        await redis.set(f"cancel:{run_id}", "1", ex=3600)
    finally:
        await redis.aclose()
    return CancelResponse(run_id=run_id, cancel_requested=True)


# ---------------------------------------------------------------------------
# Helpers exposed for the SSE endpoint (T2.10) — avoid circular imports.
# ---------------------------------------------------------------------------


def _run_info_for_test(metadata: MetadataStore, store: ObjectStore, run_id: str) -> dict[str, Any] | None:
    rec = metadata.get_run(run_id)
    if rec is None:
        return None
    manifest = _fetch_manifest(store, run_id)
    info = _record_to_info(rec, manifest)
    data: dict[str, Any] = json.loads(info.model_dump_json())
    return data


# Re-export RunStatus for easy access
__all__ = ["RunStatus", "router"]
