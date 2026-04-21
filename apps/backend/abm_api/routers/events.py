"""``GET /runs/{run_id}/events`` — SSE stream of worker progress.

Subscribes to the ``progress:{run_id}`` Redis pubsub channel via the
async redis client. Each ``PUBLISH`` frame from the worker
(:class:`RedisProgressPublisher`) is forwarded to the HTTP client as an
SSE ``data:`` event.

Stream lifecycle:
* Opens Redis pubsub subscription -> yields every message.
* Closes when the client disconnects OR when the run transitions to a
  terminal status (``completed | failed | cancelled``) in the DB.
* Client reconnects can pick up again from live pubsub (no history
  replay; SSE frames are best-effort by design).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from redis.asyncio import Redis
from sse_starlette.sse import EventSourceResponse

from ..deps.stores import MetadataDep, SettingsDep

router = APIRouter(prefix="/runs", tags=["runs"])

_TERMINAL = {"completed", "failed", "cancelled"}


@router.get("/{run_id}/events")
async def run_events(
    run_id: str,
    request: Request,
    settings: SettingsDep,
    metadata: MetadataDep,
) -> EventSourceResponse:
    """Server-Sent Events stream of :class:`ProgressEvent` frames for a run."""
    rec = metadata.get_run(run_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"run {run_id!r} not found")

    async def _gen() -> AsyncIterator[dict[str, Any]]:
        redis: Redis = Redis.from_url(settings.redis_url)
        pubsub = redis.pubsub()
        await pubsub.subscribe(f"progress:{run_id}")

        # Emit a single bootstrap event with current status so the client
        # sees something immediately even on a stale run.
        yield {"event": "status", "data": json.dumps({"run_id": run_id, "status": rec.status})}

        try:
            while True:
                if await request.is_disconnected():
                    break
                # Short timeout so we re-check disconnection + terminal status regularly.
                message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
                if message is None:
                    # Poll terminal status — when the DB flips to completed/failed/cancelled,
                    # close the stream so the client can fall back to the REST endpoint.
                    current = metadata.get_run(run_id)
                    if current is not None and current.status in _TERMINAL:
                        yield {
                            "event": "status",
                            "data": json.dumps({"run_id": run_id, "status": current.status}),
                        }
                        break
                    continue

                # pubsub message["data"] is the published string payload.
                payload = message["data"]
                if isinstance(payload, bytes):
                    payload = payload.decode("utf-8")
                yield {"event": "progress", "data": payload}
        except asyncio.CancelledError:
            # Normal path: the client disconnected and Starlette cancelled us.
            pass
        finally:
            await pubsub.unsubscribe(f"progress:{run_id}")
            await pubsub.aclose()  # type: ignore[no-untyped-call]
            await redis.aclose()

    return EventSourceResponse(_gen())


__all__ = ["router"]
