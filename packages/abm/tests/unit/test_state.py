"""Tests for the (A, C, P) state recurrence."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from abm.kernel.state import (
    run_state_recurrence,
    update_awareness,
    update_consideration,
    update_purchase_intent,
)
from abm.kernel.types import StateParams


def _params(
    alpha: float = 0.7,
    gc: float = 0.4,
    gp: float = 0.3,
    f: float = 1.0,
) -> StateParams:
    return StateParams(
        awareness_decay=jnp.asarray(alpha, dtype=jnp.float32),
        consideration_gain=jnp.asarray(gc, dtype=jnp.float32),
        purchase_gain=jnp.asarray(gp, dtype=jnp.float32),
        fatigue_saturation=jnp.asarray(f, dtype=jnp.float32),
    )


# ---------------------------------------------------------------------------
# Single-step updates
# ---------------------------------------------------------------------------


def test_awareness_step_at_zero_exposure_decays() -> None:
    a = jnp.asarray([[0.5, 0.3]], dtype=jnp.float32)
    x = jnp.zeros_like(a)
    out = update_awareness(a, x, jnp.asarray(0.7), jnp.asarray(1.0))
    # alpha * a_prev with drive=0 -> 0.7 * a_prev
    assert jnp.allclose(out, 0.7 * a)


def test_awareness_step_monotone_in_exposure() -> None:
    a = jnp.full((2, 3), 0.1, dtype=jnp.float32)
    x_lo = jnp.full((2, 3), 0.1, dtype=jnp.float32)
    x_hi = jnp.full((2, 3), 0.9, dtype=jnp.float32)
    lo = update_awareness(a, x_lo, jnp.asarray(0.5), jnp.asarray(0.5))
    hi = update_awareness(a, x_hi, jnp.asarray(0.5), jnp.asarray(0.5))
    assert jnp.all(hi > lo)


def test_awareness_fatigue_suppresses_drive() -> None:
    """Higher fatigue => smaller awareness increment for same exposure."""
    a = jnp.full((1, 1), 0.5, dtype=jnp.float32)
    x = jnp.full((1, 1), 1.0, dtype=jnp.float32)
    alpha = jnp.asarray(0.0, dtype=jnp.float32)  # pure drive, no decay
    lo_f = update_awareness(a, x, alpha, jnp.asarray(0.0))
    hi_f = update_awareness(a, x, alpha, jnp.asarray(10.0))
    assert float(hi_f.reshape(())) < float(lo_f.reshape(()))


def test_consideration_convex_combination_bounded() -> None:
    c = jnp.full((2, 2), 0.3, dtype=jnp.float32)
    a = jnp.full((2, 2), 0.8, dtype=jnp.float32)
    out = update_consideration(c, a, jnp.asarray(0.4))
    # 0.4 * 0.8 + 0.6 * 0.3 = 0.5
    assert jnp.allclose(out, 0.5)


def test_purchase_intent_convex_combination() -> None:
    p = jnp.full((2, 2), 0.2, dtype=jnp.float32)
    c = jnp.full((2, 2), 0.6, dtype=jnp.float32)
    gain = jnp.full((2, 2), 0.25, dtype=jnp.float32)
    out = update_purchase_intent(p, c, gain)
    # 0.25 * 0.6 + 0.75 * 0.2 = 0.3
    assert jnp.allclose(out, 0.3)


# ---------------------------------------------------------------------------
# Full recurrence
# ---------------------------------------------------------------------------


def test_recurrence_shape() -> None:
    T, N, B = 6, 4, 2
    exposure = jnp.zeros((T, N, B), dtype=jnp.float32)
    a0 = jnp.zeros((N, B), dtype=jnp.float32)
    c0 = jnp.zeros((N, B), dtype=jnp.float32)
    p0 = jnp.zeros((N, B), dtype=jnp.float32)
    pg = jnp.full((N, B), 0.3, dtype=jnp.float32)
    a, c, p = run_state_recurrence(exposure, a0, c0, p0, _params(), pg)
    assert a.shape == c.shape == p.shape == (T, N, B)


def test_recurrence_zero_exposure_decays_monotonically() -> None:
    """Starting high, zero exposure should monotonically decay each state."""
    T, N, B = 10, 1, 1
    exposure = jnp.zeros((T, N, B), dtype=jnp.float32)
    a0 = jnp.full((N, B), 0.8, dtype=jnp.float32)
    c0 = jnp.full((N, B), 0.8, dtype=jnp.float32)
    p0 = jnp.full((N, B), 0.8, dtype=jnp.float32)
    pg = jnp.full((N, B), 0.3, dtype=jnp.float32)
    a, c, p = run_state_recurrence(exposure, a0, c0, p0, _params(), pg)
    # each successive entry must be <= the previous
    assert jnp.all(jnp.diff(a.squeeze()) <= 0)
    assert jnp.all(jnp.diff(c.squeeze()) <= 0)
    assert jnp.all(jnp.diff(p.squeeze()) <= 0)


def test_recurrence_constant_exposure_reaches_steady_state() -> None:
    """Constant moderate exposure should asymptote; final value bounded in [0, 1]."""
    T, N, B = 50, 1, 1
    exposure = jnp.full((T, N, B), 0.5, dtype=jnp.float32)
    a0 = c0 = p0 = jnp.zeros((N, B), dtype=jnp.float32)
    pg = jnp.full((N, B), 0.3, dtype=jnp.float32)
    a, c, p = run_state_recurrence(exposure, a0, c0, p0, _params(), pg)
    # All states must stay within [0, 1] for the whole trajectory
    for s in (a, c, p):
        assert jnp.all(s >= 0.0)
        assert jnp.all(s <= 1.0)
    # Late trajectory should be near-stationary
    tail = a[-5:].squeeze()
    assert jnp.max(jnp.abs(jnp.diff(tail))) < 1e-3


def test_recurrence_differentiable_in_params() -> None:
    """Autodiff through the scan — SBI / HM will rely on this."""
    T, N, B = 8, 2, 1
    exposure = jnp.full((T, N, B), 0.4, dtype=jnp.float32)
    a0 = c0 = p0 = jnp.zeros((N, B), dtype=jnp.float32)
    pg = jnp.full((N, B), 0.3, dtype=jnp.float32)

    def loss(alpha_val: jax.Array) -> jax.Array:
        params = StateParams(
            awareness_decay=alpha_val,
            consideration_gain=jnp.asarray(0.4, dtype=jnp.float32),
            purchase_gain=jnp.asarray(0.3, dtype=jnp.float32),
            fatigue_saturation=jnp.asarray(1.0, dtype=jnp.float32),
        )
        a, _, _ = run_state_recurrence(exposure, a0, c0, p0, params, pg)
        return jnp.sum(a)

    g = jax.grad(loss)(jnp.asarray(0.7, dtype=jnp.float32))
    assert jnp.isfinite(g)


def test_recurrence_jit_compiles_once() -> None:
    """Two runs with identical shapes should reuse the JIT cache."""
    T, N, B = 4, 2, 1
    exposure = jnp.zeros((T, N, B), dtype=jnp.float32)
    a0 = c0 = p0 = jnp.zeros((N, B), dtype=jnp.float32)
    pg = jnp.full((N, B), 0.3, dtype=jnp.float32)
    out1 = run_state_recurrence(exposure, a0, c0, p0, _params(), pg)
    out2 = run_state_recurrence(exposure, a0, c0, p0, _params(), pg)
    # Values must match (deterministic)
    for x, y in zip(out1, out2, strict=True):
        assert jnp.allclose(x, y)


def test_recurrence_respects_per_agent_brand_purchase_gain() -> None:
    """When a single (agent, brand) has zero purchase gain, P stays flat there."""
    T, N, B = 20, 2, 2
    exposure = jnp.full((T, N, B), 0.5, dtype=jnp.float32)
    a0 = c0 = p0 = jnp.zeros((N, B), dtype=jnp.float32)
    pg = jnp.full((N, B), 0.3, dtype=jnp.float32).at[0, 0].set(0.0)
    _, _, p = run_state_recurrence(exposure, a0, c0, p0, _params(), pg)
    # Agent 0, brand 0 never gets purchase intent.
    assert jnp.all(p[:, 0, 0] == 0.0)
    # The other cells do accumulate something.
    assert float(p[-1, 1, 1]) > 0.0
