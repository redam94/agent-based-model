"""arq wrapper for the target-frame calibration pipeline.

Thin adapter: decode payload, build object store, call the pure body, map
its result back into an arq-friendly dict. The pure body lives in
``abm_worker.tasks.run_calibration``.

Failure handling matches ``run_optimization_task``: body-level exceptions
are caught and returned as ``{"status": "failed", ...}`` so arq records a
completed job with a failure payload rather than a blown-up retry loop.
The backend reconciles DB status on the next GET via manifest presence.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from .run_calibration import CalibrationRequest, run_calibration

log = logging.getLogger("abm_worker.calibrations")


async def run_calibration_task(
    ctx: dict[str, Any], payload: dict[str, Any],
) -> dict[str, Any]:
    del ctx
    from ..worker import _make_object_store  # noqa: PLC0415

    req = CalibrationRequest(
        calibration_id=payload["calibration_id"],
        dataset_id=payload["dataset_id"],
        config_id=payload["config_id"],
        n_waves=int(payload.get("n_waves", 3)),
        n_train=int(payload.get("n_train", 300)),
        n_posterior_samples=int(payload.get("n_posterior_samples", 500)),
        hm_threshold=float(payload.get("hm_threshold", 3.0)),
        orphan_threshold=float(payload.get("orphan_threshold", 0.9)),
        snpe_max_epochs=int(payload.get("snpe_max_epochs", 200)),
        seed=int(payload.get("seed", 0)),
    )
    store = _make_object_store()

    try:
        # SNPE training + kernel pool are blocking (torch + JAX CPU-bound).
        # Running in a thread keeps the arq event loop responsive for
        # cancellation polls / heartbeats. The worker pre-warms JAX at
        # startup so the first call doesn't pay the JIT tax here.
        result = await asyncio.to_thread(run_calibration, request=req, store=store)
    except Exception as exc:  # noqa: BLE001
        log.exception("calibration %s failed", req.calibration_id)
        return {
            "status": "failed",
            "calibration_id": req.calibration_id,
            "error": str(exc),
        }

    return {
        "status": "completed",
        "calibration_id": result.calibration_id,
        "posterior_key": result.posterior_key,
        "manifest_key": result.manifest_key,
        "n_present_moments": result.n_present_moments,
        "n_orphan_parameters": result.n_orphan_parameters,
        "validation_keys": result.validation_keys,
    }


__all__ = ["run_calibration_task"]
