"""Tests for progress hooks + cooperative cancellation."""

from __future__ import annotations

import pytest
from abm.kernel.progress import (
    Cancelled,
    EventCancelFlag,
    ProgressEvent,
    check_cancellation,
    iterate_with_progress,
    noop_progress,
    tracking_progress_hook,
)

# ---------------------------------------------------------------------------
# Progress hooks
# ---------------------------------------------------------------------------


def test_noop_progress_is_callable() -> None:
    noop_progress(ProgressEvent(phase="test", iteration=0, total=1))


def test_tracking_hook_collects_events() -> None:
    hook, events = tracking_progress_hook()
    hook(ProgressEvent(phase="a", iteration=1, total=3))
    hook(ProgressEvent(phase="a", iteration=2, total=3, loss=0.5))
    assert len(events) == 2
    assert events[1].loss == 0.5


def test_iterate_with_progress_emits_n_events() -> None:
    hook, events = tracking_progress_hook()
    iterate_with_progress(phase="iter", total=5, hook=hook)
    assert len(events) == 5
    assert [e.iteration for e in events] == [1, 2, 3, 4, 5]
    assert all(e.phase == "iter" for e in events)


def test_progress_event_is_frozen() -> None:
    event = ProgressEvent(phase="p", iteration=0, total=1)
    with pytest.raises(Exception):  # noqa: B017 - dataclass FrozenInstanceError
        event.iteration = 42  # type: ignore[misc]


def test_progress_event_optional_fields_default() -> None:
    event = ProgressEvent(phase="p", iteration=0, total=1)
    assert event.loss is None
    assert event.eta_seconds is None
    assert event.extra == {}


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------


def test_check_cancellation_noop_when_flag_none() -> None:
    check_cancellation(None)


def test_check_cancellation_noop_when_flag_unset() -> None:
    flag = EventCancelFlag()
    check_cancellation(flag)


def test_check_cancellation_raises_when_flag_set() -> None:
    flag = EventCancelFlag()
    flag.cancel()
    with pytest.raises(Cancelled):
        check_cancellation(flag)


def test_event_cancel_flag_reset() -> None:
    flag = EventCancelFlag()
    flag.cancel()
    assert flag.is_set()
    flag.reset()
    assert not flag.is_set()


def test_iterate_with_progress_respects_cancel_mid_run() -> None:
    """Cancel flag set after the first tick should abort further iterations."""
    flag = EventCancelFlag()
    ticks = 0

    def body() -> None:
        nonlocal ticks
        ticks += 1
        # After 2 ticks, flip the flag; next `check_cancellation` must raise.
        if ticks == 2:
            flag.cancel()

    with pytest.raises(Cancelled):
        iterate_with_progress(iterator=body, phase="test", total=10, cancel=flag)
    # Body ran on iters 1 and 2; the cancel check at iter 3 raised before body.
    assert ticks == 2


def test_iterate_with_progress_fires_hook_each_tick_with_body() -> None:
    hook, events = tracking_progress_hook()

    def body() -> None:
        pass

    iterate_with_progress(iterator=body, phase="fit", total=3, hook=hook)
    assert len(events) == 3
