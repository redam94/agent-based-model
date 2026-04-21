"""Progress hooks and cooperative cancellation.

Both concerns live **outside** the JIT-compiled kernel entry point. The
kernel is a pure function and cannot call back into Python mid-trace; the
worker slices work into batches (e.g., one scan block at a time, or one
iteration of an outer optimisation loop) and between batches:

1. evaluates the :class:`ProgressHook` callback (noop if not supplied); and
2. checks a :class:`CancelFlag` — typically a Redis-backed flag the API
   sets when a user POSTs ``/runs/{run_id}/cancel``.

This module is stateless and web-free; the worker wires a Redis adapter
(T2.7 / T2.11) into these protocols.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Event
from typing import Protocol

# ---------------------------------------------------------------------------
# Progress events & hooks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProgressEvent:
    """Single progress notification published between worker batches."""

    phase: str
    iteration: int
    total: int
    loss: float | None = None
    eta_seconds: float | None = None
    extra: dict[str, float] = field(default_factory=dict)


class ProgressHook(Protocol):
    """Callable invoked once per batch boundary.

    Implementations must be fast (< a few ms) and never raise — hooks running
    over Redis SSE are best-effort. If a hook raises, the worker logs and
    continues.
    """

    def __call__(self, event: ProgressEvent) -> None: ...


def noop_progress(_event: ProgressEvent) -> None:
    """Default hook: do nothing. Useful as a test / library default."""


def tracking_progress_hook() -> tuple[ProgressHook, list[ProgressEvent]]:
    """Return a ``(hook, events)`` pair that appends every call into a list.

    Handy in tests: assert hook was called with the expected number and
    content of events without rigging a custom class.
    """
    events: list[ProgressEvent] = []

    def hook(event: ProgressEvent) -> None:
        events.append(event)

    return hook, events


# ---------------------------------------------------------------------------
# Cooperative cancellation
# ---------------------------------------------------------------------------


class Cancelled(RuntimeError):  # noqa: N818 - "Cancelled" is the established ABM cancellation signal
    """Raised by :func:`check_cancellation` when the cancel flag is set."""


class CancelFlag(Protocol):
    """Minimal interface for the cancel check.

    The worker supplies a Redis-backed implementation that reads
    ``cancel:{run_id}``. Local callers can use :class:`EventCancelFlag`
    below (wraps ``threading.Event``) for tests.
    """

    def is_set(self) -> bool: ...


@dataclass
class EventCancelFlag:
    """Threading-based cancel flag. Set from one thread, checked in another."""

    event: Event = field(default_factory=Event)

    def is_set(self) -> bool:
        return self.event.is_set()

    def cancel(self) -> None:
        self.event.set()

    def reset(self) -> None:
        self.event.clear()


def check_cancellation(flag: CancelFlag | None) -> None:
    """Raise :class:`Cancelled` if ``flag`` is set; noop when ``flag`` is None."""
    if flag is not None and flag.is_set():
        raise Cancelled("run cancelled by user")


# ---------------------------------------------------------------------------
# Convenience: worker loop wrapper
# ---------------------------------------------------------------------------


def iterate_with_progress(
    iterator: Callable[[], None] | None = None,
    *,
    phase: str,
    total: int,
    hook: ProgressHook | None = None,
    cancel: CancelFlag | None = None,
) -> None:
    """Driver that runs ``total`` iterations, emitting progress and honouring cancel.

    Mostly used by long-running worker tasks (HM waves, SBI training budget)
    which break work into coarse batches. The batch computation itself is
    passed as ``iterator`` and called once per tick; it can be ``None`` for
    pure cancel/progress smoke tests.
    """
    effective_hook: ProgressHook = hook if hook is not None else noop_progress  # type: ignore[assignment]
    for i in range(total):
        check_cancellation(cancel)
        if iterator is not None:
            iterator()
        effective_hook(ProgressEvent(phase=phase, iteration=i + 1, total=total))


__all__ = [
    "CancelFlag",
    "Cancelled",
    "EventCancelFlag",
    "ProgressEvent",
    "ProgressHook",
    "check_cancellation",
    "iterate_with_progress",
    "noop_progress",
    "tracking_progress_hook",
]
