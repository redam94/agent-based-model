"""Tests for the exposure pipeline: adstock + Hill + per-agent contraction."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from abm.kernel.exposure import (
    apply_adstock,
    apply_hill,
    compute_exposure,
    per_agent_exposure,
)

# ---------------------------------------------------------------------------
# Adstock
# ---------------------------------------------------------------------------


def test_adstock_zero_input_is_zero() -> None:
    spend = jnp.zeros((4, 2, 1, 3), dtype=jnp.float32)
    decay = jnp.full((2, 3), 0.5, dtype=jnp.float32)
    out = apply_adstock(spend, decay)
    assert jnp.all(out == 0.0)
    assert out.shape == (4, 2, 1, 3)


def test_adstock_zero_decay_passes_through() -> None:
    """Adstock with decay=0 is the identity."""
    spend = jnp.arange(12, dtype=jnp.float32).reshape(4, 1, 1, 3)
    decay = jnp.zeros((1, 3), dtype=jnp.float32)
    out = apply_adstock(spend, decay)
    assert jnp.allclose(out, spend)


def test_adstock_geometric_recurrence_closed_form() -> None:
    """Impulse at t=0 followed by zeros should decay geometrically."""
    T, B, R, K = 5, 1, 1, 1
    spend = jnp.zeros((T, B, R, K), dtype=jnp.float32).at[0, 0, 0, 0].set(1.0)
    decay = jnp.full((B, K), 0.7, dtype=jnp.float32)
    out = apply_adstock(spend, decay).reshape(T)
    expected = jnp.array([0.7**i for i in range(T)], dtype=jnp.float32)
    assert jnp.allclose(out, expected, atol=1e-6)


def test_adstock_differentiable() -> None:
    T, B, R, K = 3, 2, 1, 2
    spend = jnp.ones((T, B, R, K), dtype=jnp.float32)

    def total(decay: jax.Array) -> jax.Array:
        return jnp.sum(apply_adstock(spend, decay))

    grad = jax.grad(total)(jnp.full((B, K), 0.5, dtype=jnp.float32))
    assert jnp.all(jnp.isfinite(grad))
    # Gradient w.r.t. decay is positive: larger decay means more carry.
    assert jnp.all(grad > 0.0)


# ---------------------------------------------------------------------------
# Hill
# ---------------------------------------------------------------------------


def test_hill_zero_input_is_zero() -> None:
    x = jnp.zeros((2, 1, 1, 3), dtype=jnp.float32)
    shape = jnp.full((1, 3), 1.5, dtype=jnp.float32)
    half = jnp.full((1, 3), 1.0, dtype=jnp.float32)
    out = apply_hill(x, shape, half)
    assert jnp.allclose(out, 0.0, atol=1e-5)


def test_hill_half_sat_returns_half() -> None:
    """At x = half_sat, the Hill curve returns 0.5 (by definition)."""
    half = jnp.full((1, 1), 2.0, dtype=jnp.float32)
    shape = jnp.full((1, 1), 1.5, dtype=jnp.float32)
    x = jnp.full((1, 1, 1, 1), 2.0, dtype=jnp.float32)
    out = apply_hill(x, shape, half)
    assert jnp.isclose(out, 0.5, atol=1e-4)


def test_hill_monotone_in_exposure() -> None:
    """For fixed parameters, increasing x strictly increases the Hill output."""
    x_lo = jnp.full((1, 1, 1, 1), 0.5, dtype=jnp.float32)
    x_hi = jnp.full((1, 1, 1, 1), 5.0, dtype=jnp.float32)
    shape = jnp.full((1, 1), 1.5, dtype=jnp.float32)
    half = jnp.full((1, 1), 1.0, dtype=jnp.float32)
    lo = float(apply_hill(x_lo, shape, half).reshape(()))
    hi = float(apply_hill(x_hi, shape, half).reshape(()))
    assert lo < hi


def test_hill_bounded_in_unit_interval() -> None:
    x = jnp.linspace(0.0, 100.0, 50).reshape(-1, 1, 1, 1).astype(jnp.float32)
    shape = jnp.full((1, 1), 1.5, dtype=jnp.float32)
    half = jnp.full((1, 1), 1.0, dtype=jnp.float32)
    out = apply_hill(x, shape, half)
    assert jnp.all(out >= 0.0)
    assert jnp.all(out < 1.0)


def test_hill_jacobian_finite() -> None:
    """Smoke test that jacfwd works -- T3.13 will use this for moment sensitivity."""
    shape = jnp.full((1, 1), 1.5, dtype=jnp.float32)
    half = jnp.full((1, 1), 1.0, dtype=jnp.float32)

    def f(x: jax.Array) -> jax.Array:
        return apply_hill(x[None, :, None, None], shape, half).reshape(-1)

    jac = jax.jacfwd(f)(jnp.array([0.5, 1.0, 2.0], dtype=jnp.float32))
    assert jnp.all(jnp.isfinite(jac))


# ---------------------------------------------------------------------------
# Per-agent exposure
# ---------------------------------------------------------------------------


def test_per_agent_exposure_shape_and_dtype() -> None:
    T, B, R, K, N = 4, 2, 3, 2, 5
    effective = jnp.ones((T, B, R, K), dtype=jnp.float32) * 0.5
    prefs = jnp.ones((N, K), dtype=jnp.float32) * 0.5
    region = jnp.array([0, 1, 2, 0, 1], dtype=jnp.int32)
    out = per_agent_exposure(effective, prefs, region)
    assert out.shape == (T, N, B)
    assert out.dtype == jnp.float32


def test_per_agent_exposure_routes_by_region() -> None:
    """Agents only see their own region's effective exposure."""
    T, B, R, K, N = 1, 1, 2, 1, 2
    effective = jnp.zeros((T, B, R, K), dtype=jnp.float32)
    # Region 0 = 10, region 1 = 0.
    effective = effective.at[0, 0, 0, 0].set(10.0)
    prefs = jnp.ones((N, K), dtype=jnp.float32)
    region = jnp.array([0, 1], dtype=jnp.int32)
    out = per_agent_exposure(effective, prefs, region)
    assert float(out[0, 0, 0]) == 10.0    # agent 0 in region 0
    assert float(out[0, 1, 0]) == 0.0     # agent 1 in region 1


def test_per_agent_exposure_respects_channel_weighting() -> None:
    """Per-agent channel weights should scale the contribution of each channel."""
    T, B, R, K, N = 1, 1, 1, 2, 2
    effective = jnp.ones((T, B, R, K), dtype=jnp.float32)  # all channels = 1
    prefs = jnp.array([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)   # agent 0 only sees ch 0
    region = jnp.zeros((N,), dtype=jnp.int32)
    out = per_agent_exposure(effective, prefs, region)
    assert float(out[0, 0, 0]) == 1.0
    assert float(out[0, 1, 0]) == 1.0


# ---------------------------------------------------------------------------
# End-to-end compute_exposure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T,B,R,K,N", [(4, 2, 1, 3, 5), (8, 1, 1, 1, 1)])
def test_compute_exposure_shape_end_to_end(T: int, B: int, R: int, K: int, N: int) -> None:
    spend = jnp.ones((T, B, R, K), dtype=jnp.float32)
    decay = jnp.full((B, K), 0.5, dtype=jnp.float32)
    shape = jnp.full((B, K), 1.5, dtype=jnp.float32)
    half = jnp.full((B, K), 1.0, dtype=jnp.float32)
    prefs = jnp.ones((N, K), dtype=jnp.float32) / K
    region = jnp.zeros((N,), dtype=jnp.int32)
    effective, per_agent = compute_exposure(spend, decay, shape, half, prefs, region)
    assert effective.shape == (T, B, R, K)
    assert per_agent.shape == (T, N, B)


def test_compute_exposure_is_differentiable_in_params() -> None:
    """Autodiff must reach through all three stages for calibration to work."""
    T, B, R, K, N = 3, 1, 1, 1, 2
    spend = jnp.ones((T, B, R, K), dtype=jnp.float32)
    prefs = jnp.ones((N, K), dtype=jnp.float32)
    region = jnp.zeros((N,), dtype=jnp.int32)

    def loss(params: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        decay, shape, half = params
        _, per_agent = compute_exposure(spend, decay, shape, half, prefs, region)
        return jnp.sum(per_agent)

    params = (
        jnp.full((B, K), 0.5, dtype=jnp.float32),
        jnp.full((B, K), 1.5, dtype=jnp.float32),
        jnp.full((B, K), 1.0, dtype=jnp.float32),
    )
    grads = jax.grad(loss)(params)
    assert all(jnp.all(jnp.isfinite(g)) for g in grads)
