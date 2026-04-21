"""arq wrapper for the full HM + SBI + HMC calibration pipeline.

MVP body marks the job failed with a clear message. The pure pipeline
exists in pieces under :mod:`abm.calibration` (hm.core / sbi.train /
hmc.obs_layer) and in :mod:`abm.calibration.sbi.artifacts` (posterior
writer). A later session wires them end-to-end behind this worker task.

Why the POST endpoint is real despite the worker stub: downstream callers
(``/optimizations``) validate ``calibration_id`` and the frontend lists
calibrations by status. Returning 501 from the endpoint would force every
caller to special-case that, whereas a queued record with a failing worker
task surfaces failure as data, not as a protocol exception.
"""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger("abm_worker.calibrations")


async def run_calibration_task(ctx: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    del ctx
    cal_id = payload.get("calibration_id")
    log.warning(
        "calibration %s: worker body not yet wired; HM/SBI/HMC modules exist pure-form "
        "under packages/abm/src/abm/calibration but lack end-to-end glue",
        cal_id,
    )
    return {
        "status": "failed",
        "calibration_id": cal_id,
        "error": (
            "run_calibration_task is a scaffolding stub. Submit + metadata work; the worker "
            "body composing abm.calibration.hm + sbi + hmc + artifacts lands in a later "
            "session. For optimization testing, write a posterior.parquet under "
            "calibrations/{id}/ manually."
        ),
    }
