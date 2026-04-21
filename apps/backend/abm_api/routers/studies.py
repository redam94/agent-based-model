"""``/studies`` router.

Studies dispatch to kind-specific worker tasks. The endpoint is real:
accept/validate/persist/enqueue/return 202. The *executor* in the worker
(:func:`run_study_task`) currently marks every kind failed with a clear
"worker body not implemented" message. The per-kind bodies land with
T5.1 (study launcher) using existing pure modules under
:mod:`abm.studies` (Sobol/Morris/LHS/UQ/power/prior-sensitivity).

The separation keeps the HTTP surface stable: frontends can submit studies,
watch status, and render manifests without coupling to the worker's
execution maturity.
"""

from __future__ import annotations

from datetime import UTC, datetime

from abm_contracts import StudyInfo, StudySubmit, StudySummary
from arq.connections import RedisSettings, create_pool
from fastapi import APIRouter, HTTPException, status

from ..deps.stores import MetadataDep, SettingsDep
from ..metadata import StudyRecord

router = APIRouter(prefix="/studies", tags=["studies"])


def _record_to_info(rec: StudyRecord) -> StudyInfo:
    return StudyInfo(
        study_id=rec.study_id,
        kind=rec.kind,  # type: ignore[arg-type]
        calibration_id=rec.calibration_id,
        n_samples=rec.n_samples,
        status=rec.status,  # type: ignore[arg-type]
        created_at=rec.created_at,
        completed_at=rec.completed_at,
        error=rec.error,
        manifest_key=rec.manifest_key,
    )


_KERNEL_KINDS = {"sobol", "morris", "uq", "power"}


@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def submit_study(
    body: StudySubmit, settings: SettingsDep, metadata: MetadataDep,
) -> StudyInfo:
    if body.kind in _KERNEL_KINDS and (body.dataset_id is None or body.config_id is None):
        raise HTTPException(
            status_code=422,
            detail=(
                f"study kind {body.kind!r} simulates the kernel; dataset_id + config_id "
                "are required"
            ),
        )

    existing = metadata.get_study(body.study_id)
    if existing is not None and existing.status == "completed":
        return _record_to_info(existing)

    rec = StudyRecord(
        study_id=body.study_id,
        kind=body.kind,
        calibration_id=body.calibration_id,
        n_samples=body.n_samples,
        status="queued",
        created_at=datetime.now(UTC),
        completed_at=None,
        error=None,
        manifest_key=None,
    )
    metadata.upsert_study(rec)

    pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    try:
        await pool.enqueue_job(
            "run_study_task",
            {
                "study_id": body.study_id,
                "kind": body.kind,
                "calibration_id": body.calibration_id,
                "dataset_id": body.dataset_id,
                "config_id": body.config_id,
                "n_samples": body.n_samples,
                "extras": body.extras,
            },
            _job_id=body.study_id,
        )
    finally:
        await pool.close()

    return _record_to_info(rec)


@router.get("", response_model=list[StudySummary])
def list_studies(metadata: MetadataDep, limit: int = 50, offset: int = 0) -> list[StudySummary]:
    return [
        StudySummary(
            study_id=r.study_id,
            kind=r.kind,  # type: ignore[arg-type]
            status=r.status,  # type: ignore[arg-type]
            created_at=r.created_at,
        )
        for r in metadata.list_studies(limit=limit, offset=offset)
    ]


@router.get("/{study_id}", response_model=StudyInfo)
def get_study(study_id: str, metadata: MetadataDep) -> StudyInfo:
    rec = metadata.get_study(study_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"study {study_id!r} not found")
    return _record_to_info(rec)


__all__ = ["router"]
