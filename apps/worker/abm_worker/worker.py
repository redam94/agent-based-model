"""arq worker entrypoint. Stubbed in P0; task wrappers added in P2+ (T2.7, T2.8, ...)."""

from __future__ import annotations

import os
from typing import Any, ClassVar

from arq.connections import RedisSettings


async def noop(_ctx: dict[str, Any]) -> str:
    return "ok"


def _redis_settings() -> RedisSettings:
    url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    return RedisSettings.from_dsn(url)


class WorkerSettings:
    """Minimal arq settings; Redis URL supplied via REDIS_URL env var."""

    functions: ClassVar[list[Any]] = [noop]
    max_jobs: ClassVar[int] = 4
    redis_settings: ClassVar[RedisSettings] = _redis_settings()

