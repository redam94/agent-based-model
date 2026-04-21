"""Redis-backed progress publisher + cancel flag adapter.

The kernel-side protocols (``ProgressHook``, ``CancelFlag``) are defined in
:mod:`abm.kernel.progress`. This module is the worker-specific concrete
implementation: hooks publish to Redis pubsub; cancel reads the
``cancel:{run_id}`` key.

All Redis interactions here are synchronous (``redis`` not ``redis.asyncio``)
because arq tasks already run inside an event loop and we want to avoid
nested-loop shenanigans. The publisher is fire-and-forget.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass

import redis
from abm.kernel.progress import ProgressEvent


def _channel(run_id: str) -> str:
    return f"progress:{run_id}"


def _cancel_key(run_id: str) -> str:
    return f"cancel:{run_id}"


@dataclass
class RedisProgressPublisher:
    """Fire-and-forget progress publisher.

    Instantiate once per run; call it like ``publish(event)`` and the event
    is JSON-encoded and PUBLISHed. Failures are logged and swallowed — a
    dropped progress frame must never crash the run.
    """

    client: redis.Redis
    run_id: str

    def __call__(self, event: ProgressEvent) -> None:
        payload = json.dumps(
            {
                "run_id": self.run_id,
                "phase": event.phase,
                "iteration": event.iteration,
                "total": event.total,
                "loss": event.loss,
                "eta_seconds": event.eta_seconds,
            },
            separators=(",", ":"),
        )
        # Best-effort: we never fail a run because SSE lost a frame.
        with contextlib.suppress(redis.RedisError):
            self.client.publish(_channel(self.run_id), payload)


@dataclass
class RedisCancelFlag:
    """Cancel flag backed by the ``cancel:{run_id}`` key in Redis."""

    client: redis.Redis
    run_id: str

    def is_set(self) -> bool:
        try:
            # redis-py's stubs cover sync and async clients with the same signature,
            # so the return type is annotated as a union; cast to int for the sync path.
            count: int = int(self.client.exists(_cancel_key(self.run_id)))  # type: ignore[arg-type]
            return count > 0
        except redis.RedisError:
            # If Redis is flaky, prefer to keep running rather than crash.
            return False


__all__ = [
    "RedisCancelFlag",
    "RedisProgressPublisher",
]
