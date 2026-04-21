"""Unit tests for the worker progress publisher + cancel flag.

Uses ``fakeredis`` -- lightweight in-memory redis so tests do not need
a real Redis running.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import pytest
from abm.kernel.progress import ProgressEvent


@dataclass
class _FakeRedis:
    """Minimal stand-in for redis.Redis: exists + publish + set + delete."""

    published: list[tuple[str, str]]
    keys: dict[str, str]

    def publish(self, channel: str, message: str) -> None:
        self.published.append((channel, message))

    def exists(self, key: str) -> int:
        return 1 if key in self.keys else 0

    def set(self, key: str, value: str) -> None:
        self.keys[key] = value

    def delete(self, key: str) -> None:
        self.keys.pop(key, None)


@pytest.fixture
def fake() -> _FakeRedis:
    return _FakeRedis(published=[], keys={})


def test_progress_publisher_publishes_json(fake: _FakeRedis) -> None:
    from abm_worker.progress import RedisProgressPublisher

    pub = RedisProgressPublisher(client=fake, run_id="run1")
    pub(ProgressEvent(phase="simulate", iteration=3, total=10, loss=0.125))

    assert len(fake.published) == 1
    channel, payload = fake.published[0]
    assert channel == "progress:run1"
    data = json.loads(payload)
    assert data["phase"] == "simulate"
    assert data["iteration"] == 3
    assert data["loss"] == 0.125
    assert data["run_id"] == "run1"


def test_progress_publisher_swallows_redis_errors(fake: _FakeRedis) -> None:
    """A failed publish must not crash the run."""
    import redis as redis_pkg
    from abm_worker.progress import RedisProgressPublisher

    class _BadRedis(_FakeRedis):
        def publish(self, channel: str, message: str) -> None:
            raise redis_pkg.ConnectionError("boom")

    pub = RedisProgressPublisher(client=_BadRedis(published=[], keys={}), run_id="r")
    pub(ProgressEvent(phase="p", iteration=0, total=1))
    # No exception raised.


def test_cancel_flag_detects_key(fake: _FakeRedis) -> None:
    from abm_worker.progress import RedisCancelFlag

    flag = RedisCancelFlag(client=fake, run_id="run1")
    assert not flag.is_set()
    fake.set("cancel:run1", "1")
    assert flag.is_set()


def test_cancel_flag_is_run_id_scoped(fake: _FakeRedis) -> None:
    from abm_worker.progress import RedisCancelFlag

    fake.set("cancel:other_run", "1")
    flag = RedisCancelFlag(client=fake, run_id="run1")
    assert not flag.is_set()


def test_cancel_flag_swallows_redis_errors() -> None:
    """If Redis is flaky, default to not-cancelled so the run continues."""
    import redis as redis_pkg
    from abm_worker.progress import RedisCancelFlag

    class _BadRedis(_FakeRedis):
        def exists(self, key: str) -> int:
            raise redis_pkg.ConnectionError("boom")

    flag = RedisCancelFlag(client=_BadRedis(published=[], keys={}), run_id="r")
    assert not flag.is_set()
