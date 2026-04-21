"""arq worker entrypoint.

Wires the ``run_simulation_task`` coroutine into arq + Redis: the api
enqueues jobs with ``_job_id=run_id``; this worker dispatches them to the
``abm_worker.tasks.run_simulation.run_simulation`` body, publishing progress
to ``progress:{run_id}`` and honouring ``cancel:{run_id}``.

JAX pre-warm: the first kernel call per worker pays a few hundred ms of
JIT compile. We do that once at startup so user-facing latency on the first
real job is small.
"""

from __future__ import annotations

import contextlib
import logging
import os
from typing import Any, ClassVar

import redis
from abm.io.object_store import ObjectStore, S3ObjectStore
from abm.kernel.progress import Cancelled
from arq.connections import RedisSettings

from .progress import RedisCancelFlag, RedisProgressPublisher
from .tasks.run_calibration_task import run_calibration_task
from .tasks.run_optimization_task import run_optimization_task
from .tasks.run_simulation import SimulationRequest, run_simulation
from .tasks.run_study_task import run_study_task

log = logging.getLogger("abm_worker")


# ---------------------------------------------------------------------------
# Wiring: object store + redis clients
# ---------------------------------------------------------------------------


def _redis_url() -> str:
    return os.environ.get("REDIS_URL", "redis://localhost:6379/0")


def _redis_settings() -> RedisSettings:
    return RedisSettings.from_dsn(_redis_url())


def _make_object_store() -> ObjectStore:
    bucket = os.environ.get("S3_BUCKET", "abm")
    endpoint = os.environ.get("S3_ENDPOINT_URL")
    region = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
    return S3ObjectStore(bucket=bucket, endpoint_url=endpoint, region_name=region)


def _make_sync_redis() -> redis.Redis:
    return redis.Redis.from_url(_redis_url())


# ---------------------------------------------------------------------------
# Task entrypoints
# ---------------------------------------------------------------------------


async def run_simulation_task(ctx: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """arq-visible task. Thin wrapper: decode payload, wire progress+cancel, call pure task.

    arq invokes this inside its asyncio loop; the underlying
    :func:`run_simulation` body is sync (CPU-bound JAX), so we do not try
    to run it inside the event loop -- we call it directly. For very long
    kernels we can later offload to ``asyncio.to_thread`` to keep the worker
    responsive to cancellation.
    """
    del ctx  # reserved for future arq context
    req = SimulationRequest(
        run_id=payload["run_id"],
        dataset_id=payload["dataset_id"],
        config_id=payload["config_id"],
        seed=int(payload["seed"]),
        scenario_id=payload.get("scenario_id"),
        dataset_fingerprint=payload["dataset_fingerprint"],
        config_fingerprint=payload["config_fingerprint"],
        code_version=payload["code_version"],
    )

    store = _make_object_store()
    sync_redis = _make_sync_redis()
    hook = RedisProgressPublisher(client=sync_redis, run_id=req.run_id)
    cancel = RedisCancelFlag(client=sync_redis, run_id=req.run_id)

    try:
        result = run_simulation(request=req, store=store, hook=hook, cancel=cancel)
    except Cancelled:
        log.info("run %s cancelled", req.run_id)
        return {"status": "cancelled", "run_id": req.run_id}
    finally:
        with contextlib.suppress(Exception):
            sync_redis.close()

    return {
        "status": "completed",
        "run_id": result.run_id,
        "manifest_key": result.manifest_key,
    }


async def noop(_ctx: dict[str, Any]) -> str:
    return "ok"


# ---------------------------------------------------------------------------
# Startup / shutdown hooks
# ---------------------------------------------------------------------------


async def on_startup(_ctx: dict[str, Any]) -> None:
    """Pre-warm JAX: first kernel call JITs for ~hundreds of ms; eat it here.

    Deliberately late-imported so test collection does not pay the cost.
    """
    log.info("worker startup: pre-warming JAX JIT cache")
    # Lazy imports: keep them inside the try so import failures log rather than
    # crash the worker at startup.
    try:
        import jax  # noqa: PLC0415
        import jax.numpy as jnp  # noqa: PLC0415

        jax.jit(jnp.sum)(jnp.ones((4,), dtype=jnp.float32))
    except Exception as exc:
        log.warning("JAX pre-warm failed: %s", exc)


async def on_shutdown(_ctx: dict[str, Any]) -> None:
    log.info("worker shutdown")


# ---------------------------------------------------------------------------
# arq WorkerSettings
# ---------------------------------------------------------------------------


class WorkerSettings:
    """arq WorkerSettings; ``arq abm_worker.worker.WorkerSettings`` reads this."""

    functions: ClassVar[list[Any]] = [
        run_simulation_task,
        run_optimization_task,
        run_study_task,
        run_calibration_task,
        noop,
    ]
    max_jobs: ClassVar[int] = int(os.environ.get("ABM_WORKER_MAX_JOBS", "4"))
    redis_settings: ClassVar[RedisSettings] = _redis_settings()
    on_startup = staticmethod(on_startup)
    on_shutdown = staticmethod(on_shutdown)
    # arq uses the function's ``__name__`` as the lookup key by default, but
    # the API enqueues under the name "run_simulation_task" -- make it explicit.
    job_timeout: ClassVar[int] = int(os.environ.get("ABM_WORKER_JOB_TIMEOUT", "3600"))


