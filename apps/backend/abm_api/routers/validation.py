"""Validation report + publish gate endpoints (T4.13, T4.14).

Routes:

* ``GET  /calibrations/{cal_id}/validation`` -- full validation report
  bundle (all validator JSON files the calibration produced).
* ``POST /calibrations/{cal_id}/publish``   -- evaluates the publish gate
  from the bundle and returns the pass / fail decision. **Enforced from
  day one**: the endpoint 409s (Conflict) when the gate does not pass.

The endpoints read from the calibration's S3 prefix -- written by the
worker-side calibration task (not in this phase). Until T4.14 is live
end-to-end, the endpoints return 404 for missing reports, 409 for
failing gates, 200 only when every required validator exists and passes.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from abm.validation import GateResult, ValidationReport, publish_gate
from fastapi import APIRouter, HTTPException, status

from ..deps.stores import ObjectStoreDep

router = APIRouter(prefix="/calibrations", tags=["calibrations-validation"])

_log = logging.getLogger(__name__)

# Conventional S3 layout: one JSON per validator under
# ``calibrations/{cal_id}/validation/{check_name}.json``.
_VALIDATION_PREFIX = "calibrations/{cal_id}/validation"
_REQUIRED_CHECKS: tuple[str, ...] = ("ppc", "recovery", "invariance")
_OPTIONAL_CHECKS: tuple[str, ...] = ("sbc",)


def _read_report(store: Any, cal_id: str, check: str) -> ValidationReport | None:
    key = f"{_VALIDATION_PREFIX.format(cal_id=cal_id)}/{check}.json"
    try:
        raw = store.get_bytes(key)
    except Exception:
        return None
    payload = json.loads(raw)
    return ValidationReport(
        check_name=payload["check_name"],
        passed=bool(payload["passed"]),
        summary=str(payload.get("summary", "")),
        metrics=dict(payload.get("metrics", {}) or {}),
        blocks=payload.get("blocks"),
    )


@router.get("/{cal_id}/validation")
def get_validation(cal_id: str, store: ObjectStoreDep) -> dict[str, Any]:
    """Return every validation report found for the calibration.

    Missing reports are listed by name under ``missing``; present ones
    are returned in full. The response is UI-ready without any further
    processing.
    """
    present: dict[str, Any] = {}
    missing: list[str] = []
    for check in _REQUIRED_CHECKS + _OPTIONAL_CHECKS:
        rep = _read_report(store, cal_id, check)
        if rep is None:
            missing.append(check)
        else:
            present[check] = rep.to_json_dict()
    if not present:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "calibration_id": cal_id,
                "message": "no validation reports found for this calibration",
            },
        )
    return {
        "calibration_id": cal_id,
        "reports": present,
        "missing": missing,
    }


@router.post("/{cal_id}/publish")
def publish(cal_id: str, store: ObjectStoreDep) -> dict[str, Any]:
    """Evaluate the publish gate and return its decision.

    On failure returns 409 with the gate payload so the UI can render
    which checks failed. On success returns 200 with the same payload
    plus ``published: true`` -- the gate fires from day one, per the
    plan's "enforced from day one" rule.
    """
    ppc = _read_report(store, cal_id, "ppc")
    recovery = _read_report(store, cal_id, "recovery")
    invariance = _read_report(store, cal_id, "invariance")
    sbc = _read_report(store, cal_id, "sbc")

    gate: GateResult = publish_gate(
        ppc=ppc, recovery=recovery, invariance=invariance, sbc=sbc,
    )

    payload: dict[str, Any] = {
        "calibration_id": cal_id,
        "passed": gate.passed,
        "summary": gate.summary,
        "failing_checks": list(gate.failing_checks),
        "n_reports": len(gate.reports),
        "report_names": [r.check_name for r in gate.reports],
    }

    if not gate.passed:
        # 409 Conflict: resource cannot be published in its current state
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=payload,
        )
    return {"published": True, **payload}
