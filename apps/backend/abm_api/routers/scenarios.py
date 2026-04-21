"""``/scenarios`` router.

Scenarios persist per-channel spend multipliers + an acknowledgement flag.
No worker task is needed: a scenario is pure declarative state that
downstream endpoints (``/runs``, ``/optimizations``) consume by id.

Support-distance classification is a *computed* property -- the classifier
lives in ``abm.validation.support_distance`` and requires a calibration's
stored design matrix. The contract carries the field so clients can render
a badge; the MVP writes ``unknown`` until a ``POST /calibrations/{id}/
classify_scenario`` endpoint lands. Clients are expected to re-classify
via that endpoint when it exists; the UI already renders a safe fallback.
"""

from __future__ import annotations

from datetime import UTC, datetime

from abm_contracts import ScenarioInfo, ScenarioSubmit, ScenarioSummary
from fastapi import APIRouter, HTTPException, status

from ..deps.stores import MetadataDep
from ..metadata import ScenarioRecord

router = APIRouter(prefix="/scenarios", tags=["scenarios"])


def _record_to_info(rec: ScenarioRecord) -> ScenarioInfo:
    return ScenarioInfo(
        scenario_id=rec.scenario_id,
        description=rec.description,
        spend_multipliers=rec.spend_multipliers,
        acknowledged_extrapolation=rec.acknowledged_extrapolation,
        support_class=rec.support_class,  # type: ignore[arg-type]
        created_at=rec.created_at,
    )


@router.post("", response_model=ScenarioInfo, status_code=status.HTTP_201_CREATED)
def create_scenario(
    body: ScenarioSubmit, metadata: MetadataDep,
) -> ScenarioInfo:
    if any(v <= 0 for v in body.spend_multipliers.values()):
        raise HTTPException(
            status_code=422,
            detail="spend_multipliers must be strictly positive",
        )
    rec = ScenarioRecord(
        scenario_id=body.scenario_id,
        description=body.description,
        spend_multipliers=body.spend_multipliers,
        acknowledged_extrapolation=body.acknowledged_extrapolation,
        support_class="unknown",
        created_at=datetime.now(UTC),
    )
    metadata.upsert_scenario(rec)
    return _record_to_info(rec)


@router.get("", response_model=list[ScenarioSummary])
def list_scenarios(metadata: MetadataDep, limit: int = 50, offset: int = 0) -> list[ScenarioSummary]:
    return [
        ScenarioSummary(
            scenario_id=r.scenario_id,
            support_class=r.support_class,  # type: ignore[arg-type]
            created_at=r.created_at,
        )
        for r in metadata.list_scenarios(limit=limit, offset=offset)
    ]


@router.get("/{scenario_id}", response_model=ScenarioInfo)
def get_scenario(scenario_id: str, metadata: MetadataDep) -> ScenarioInfo:
    rec = metadata.get_scenario(scenario_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"scenario {scenario_id!r} not found")
    return _record_to_info(rec)


__all__ = ["router"]
