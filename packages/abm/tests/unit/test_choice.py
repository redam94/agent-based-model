"""Tests for the MNL choice module."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from abm.kernel.choice import compute_choice_probabilities
from abm.kernel.types import ChoiceParams


def _params(tau: float = 1.0, outside: float = 0.0) -> ChoiceParams:
    return ChoiceParams(
        mnl_scale=jnp.asarray(tau, dtype=jnp.float32),
        outside_option_intercept=jnp.asarray(outside, dtype=jnp.float32),
    )


def test_probs_sum_to_one() -> None:
    T, N, B, R = 3, 5, 4, 2
    pi = jnp.zeros((T, N, B), dtype=jnp.float32)
    aff = jnp.ones((N, B), dtype=jnp.float32) / B
    price = jnp.ones((T, B, R), dtype=jnp.float32)
    region = jnp.zeros((N,), dtype=jnp.int32)
    ps = jnp.zeros((N,), dtype=jnp.float32)
    bp, op = compute_choice_probabilities(pi, aff, price, region, ps, _params())
    assert bp.shape == (T, N, B)
    assert op.shape == (T, N)
    total = jnp.sum(bp, axis=-1) + op
    assert jnp.allclose(total, 1.0, atol=1e-5)


def test_uniform_utility_gives_uniform_probs() -> None:
    """With all brand utilities equal and outside intercept = -inf, brands equi-share."""
    T, N, B, R = 1, 2, 3, 1
    pi = jnp.zeros((T, N, B), dtype=jnp.float32)
    aff = jnp.ones((N, B), dtype=jnp.float32)
    price = jnp.ones((T, B, R), dtype=jnp.float32)
    region = jnp.zeros((N,), dtype=jnp.int32)
    ps = jnp.zeros((N,), dtype=jnp.float32)
    bp, op = compute_choice_probabilities(
        pi, aff, price, region, ps, _params(outside=-1e6)
    )
    assert jnp.allclose(bp, 1.0 / B, atol=1e-4)
    assert jnp.allclose(op, 0.0, atol=1e-4)


def test_higher_intent_increases_brand_prob() -> None:
    T, N, B, R = 1, 1, 2, 1
    aff = jnp.ones((N, B), dtype=jnp.float32)
    price = jnp.ones((T, B, R), dtype=jnp.float32)
    region = jnp.zeros((N,), dtype=jnp.int32)
    ps = jnp.zeros((N,), dtype=jnp.float32)

    # Brand 0 much higher purchase intent
    pi = jnp.asarray([[[2.0, 0.0]]], dtype=jnp.float32)
    bp, _ = compute_choice_probabilities(pi, aff, price, region, ps, _params(tau=1.0))
    assert float(bp[0, 0, 0]) > float(bp[0, 0, 1])


def test_higher_tau_sharpens_choice() -> None:
    """Larger temperature concentrates probability on the top brand."""
    T, N, B, R = 1, 1, 2, 1
    pi = jnp.asarray([[[1.0, 0.0]]], dtype=jnp.float32)
    aff = jnp.ones((N, B), dtype=jnp.float32)
    price = jnp.ones((T, B, R), dtype=jnp.float32)
    region = jnp.zeros((N,), dtype=jnp.int32)
    ps = jnp.zeros((N,), dtype=jnp.float32)
    bp_soft, _ = compute_choice_probabilities(pi, aff, price, region, ps, _params(tau=0.1))
    bp_hard, _ = compute_choice_probabilities(pi, aff, price, region, ps, _params(tau=10.0))
    # The top brand (0) gets more mass under higher tau.
    assert float(bp_hard[0, 0, 0]) > float(bp_soft[0, 0, 0])


def test_price_sensitivity_penalises_expensive_brand() -> None:
    """Price-sensitive agent should prefer the cheaper brand."""
    T, N, B = 1, 1, 2
    pi = jnp.zeros((T, N, B), dtype=jnp.float32)
    aff = jnp.ones((N, B), dtype=jnp.float32)
    # Brand 0 cheap (1.0), brand 1 expensive (10.0)
    price = jnp.asarray([[[1.0], [10.0]]], dtype=jnp.float32)
    region = jnp.zeros((N,), dtype=jnp.int32)
    ps_high = jnp.asarray([2.0], dtype=jnp.float32)
    bp, _ = compute_choice_probabilities(pi, aff, price, region, ps_high, _params())
    assert float(bp[0, 0, 0]) > float(bp[0, 0, 1])


def test_outside_intercept_pulls_probability_away_from_brands() -> None:
    T, N, B, R = 1, 1, 2, 1
    pi = jnp.zeros((T, N, B), dtype=jnp.float32)
    aff = jnp.ones((N, B), dtype=jnp.float32)
    price = jnp.ones((T, B, R), dtype=jnp.float32)
    region = jnp.zeros((N,), dtype=jnp.int32)
    ps = jnp.zeros((N,), dtype=jnp.float32)
    bp_low, op_low = compute_choice_probabilities(pi, aff, price, region, ps, _params(outside=-5.0))
    bp_hi, op_hi = compute_choice_probabilities(pi, aff, price, region, ps, _params(outside=5.0))
    assert float(op_hi[0, 0]) > float(op_low[0, 0])
    assert jnp.sum(bp_hi) < jnp.sum(bp_low)


def test_routes_price_by_region() -> None:
    """Agents in different regions should face different prices."""
    T, N, B = 1, 2, 1
    pi = jnp.zeros((T, N, B), dtype=jnp.float32)
    aff = jnp.ones((N, B), dtype=jnp.float32)
    price = jnp.asarray([[[1.0, 100.0]]], dtype=jnp.float32)  # cheap in region 0, expensive in region 1
    region = jnp.asarray([0, 1], dtype=jnp.int32)
    ps = jnp.asarray([2.0, 2.0], dtype=jnp.float32)
    bp, _ = compute_choice_probabilities(pi, aff, price, region, ps, _params())
    # Agent 0 (cheap region) has higher brand prob than agent 1.
    assert float(bp[0, 0, 0]) > float(bp[0, 1, 0])


def test_differentiable_in_parameters() -> None:
    T, N, B, R = 2, 2, 2, 1
    pi = jnp.full((T, N, B), 0.5, dtype=jnp.float32)
    aff = jnp.full((N, B), 0.5, dtype=jnp.float32)
    price = jnp.ones((T, B, R), dtype=jnp.float32)
    region = jnp.zeros((N,), dtype=jnp.int32)
    ps = jnp.zeros((N,), dtype=jnp.float32)

    def loss(tau_val: jax.Array) -> jax.Array:
        params = ChoiceParams(
            mnl_scale=tau_val,
            outside_option_intercept=jnp.asarray(0.0, dtype=jnp.float32),
        )
        bp, _ = compute_choice_probabilities(pi, aff, price, region, ps, params)
        return jnp.sum(bp)

    g = jax.grad(loss)(jnp.asarray(1.0, dtype=jnp.float32))
    assert jnp.isfinite(g)


@pytest.mark.parametrize("B", [1, 3, 10])
def test_shapes_handle_various_brand_counts(B: int) -> None:
    T, N, R = 4, 3, 1
    pi = jnp.zeros((T, N, B), dtype=jnp.float32)
    aff = jnp.ones((N, B), dtype=jnp.float32)
    price = jnp.ones((T, B, R), dtype=jnp.float32)
    region = jnp.zeros((N,), dtype=jnp.int32)
    ps = jnp.zeros((N,), dtype=jnp.float32)
    bp, op = compute_choice_probabilities(pi, aff, price, region, ps, _params())
    assert bp.shape == (T, N, B)
    assert op.shape == (T, N)
