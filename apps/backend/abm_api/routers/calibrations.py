"""``/calibrations`` router.

Calibrations POST accepts a dataset + config, persists a queued record,
and enqueues ``run_calibration_task``. The worker runs HM -> SNPE against
the dataset's observed target frames (``brand_sales_target`` /
``brand_share_target`` / ``funnel_target``) and writes
``calibrations/{id}/posterior.parquet`` + ``manifest.json``.

Status reconciliation on GET mirrors ``/runs``: the worker doesn't touch
the DB directly, so we probe the manifest key on read and flip
``queued``/``running`` to ``completed`` when the manifest is present.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from abm_contracts import (
    CalibrationInfo,
    CalibrationSubmit,
    CalibrationSubmitResponse,
    CalibrationSummary,
)
from arq.connections import RedisSettings, create_pool
from fastapi import APIRouter, HTTPException, status

from ..deps.stores import MetadataDep, ObjectStoreDep, SettingsDep
from ..metadata import CalibrationRecord

router = APIRouter(prefix="/calibrations", tags=["calibrations"])


def _record_to_info(rec: CalibrationRecord) -> CalibrationInfo:
    return CalibrationInfo(
        calibration_id=rec.calibration_id,
        dataset_id=rec.dataset_id,
        config_id=rec.config_id,
        n_waves=rec.n_waves,
        status=rec.status,  # type: ignore[arg-type]
        created_at=rec.created_at,
        completed_at=rec.completed_at,
        error=rec.error,
        manifest_key=rec.manifest_key,
    )


@router.post("", response_model=CalibrationSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
async def submit_calibration(
    body: CalibrationSubmit, settings: SettingsDep, metadata: MetadataDep,
) -> CalibrationSubmitResponse:
    if metadata.get_dataset(body.dataset_id) is None:
        raise HTTPException(status_code=404, detail=f"dataset {body.dataset_id!r} not found")
    if metadata.get_config(body.config_id) is None:
        raise HTTPException(status_code=404, detail=f"config {body.config_id!r} not found")

    existing = metadata.get_calibration(body.calibration_id)
    if existing is not None and existing.status == "completed":
        return CalibrationSubmitResponse(
            calibration_id=body.calibration_id, status="completed", deduplicated=True,
        )

    rec = CalibrationRecord(
        calibration_id=body.calibration_id,
        dataset_id=body.dataset_id,
        config_id=body.config_id,
        n_waves=body.n_waves,
        status="queued",
        created_at=datetime.now(UTC),
        completed_at=None,
        error=None,
        manifest_key=None,
    )
    metadata.upsert_calibration(rec)

    pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    try:
        await pool.enqueue_job(
            "run_calibration_task",
            {
                "calibration_id": body.calibration_id,
                "dataset_id": body.dataset_id,
                "config_id": body.config_id,
                "n_waves": body.n_waves,
                "n_posterior_samples": body.n_posterior_samples,
            },
            _job_id=body.calibration_id,
        )
    finally:
        await pool.close()

    return CalibrationSubmitResponse(
        calibration_id=body.calibration_id, status="queued", deduplicated=False,
    )


@router.get("", response_model=list[CalibrationSummary])
def list_calibrations(
    metadata: MetadataDep, limit: int = 50, offset: int = 0,
) -> list[CalibrationSummary]:
    return [
        CalibrationSummary(
            calibration_id=r.calibration_id,
            status=r.status,  # type: ignore[arg-type]
            created_at=r.created_at,
        )
        for r in metadata.list_calibrations(limit=limit, offset=offset)
    ]


def _manifest_key(cal_id: str) -> str:
    return f"calibrations/{cal_id}/manifest.json"


def _fetch_manifest(store, cal_id: str) -> dict | None:
    key = _manifest_key(cal_id)
    try:
        raw = store.get_bytes(key)
    except Exception:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


@router.get("/{calibration_id}", response_model=CalibrationInfo)
def get_calibration(
    calibration_id: str, metadata: MetadataDep, store: ObjectStoreDep,
) -> CalibrationInfo:
    rec = metadata.get_calibration(calibration_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"calibration {calibration_id!r} not found")
    # Worker writes manifest.json but does not touch the DB; reconcile here.
    if rec.status in ("queued", "running"):
        manifest = _fetch_manifest(store, calibration_id)
        if manifest is not None:
            metadata.update_calibration_status(
                calibration_id, status="completed",
                manifest_key=_manifest_key(calibration_id),
            )
            rec = metadata.get_calibration(calibration_id) or rec
    return _record_to_info(rec)


__all__ = ["router"]
