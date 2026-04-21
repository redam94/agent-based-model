"""Tests for segment-level aggregation."""

from __future__ import annotations

import jax.numpy as jnp
from abm.kernel.aggregation import (
    aggregate_brand_sales_and_share,
    aggregate_state_to_segment,
)


def test_sales_sum_to_prob_total() -> None:
    """sum over (B, R) of sales equals sum over (N, B) of brand_prob each period."""
    T, R = 3, 2
    # Random but deterministic probs
    bp = jnp.asarray(
        [[[0.1, 0.2], [0.3, 0.1], [0.2, 0.4], [0.0, 0.5], [0.1, 0.1], [0.2, 0.2]]] * T,
        dtype=jnp.float32,
    )
    region = jnp.asarray([0, 0, 0, 1, 1, 1], dtype=jnp.int32)
    sales, _ = aggregate_brand_sales_and_share(bp, region, n_regions=R)
    per_period_total_from_probs = jnp.sum(bp, axis=(1, 2))
    per_period_total_from_sales = jnp.sum(sales, axis=(1, 2))
    assert jnp.allclose(per_period_total_from_probs, per_period_total_from_sales, atol=1e-5)


def test_share_equals_region_mean_of_prob() -> None:
    """Share is expected brand prob averaged over agents in the region."""
    R = 2
    bp = jnp.asarray([[[0.4, 0.1], [0.2, 0.3], [0.1, 0.2], [0.5, 0.0]]], dtype=jnp.float32)
    region = jnp.asarray([0, 0, 1, 1], dtype=jnp.int32)
    _, share = aggregate_brand_sales_and_share(bp, region, n_regions=R)
    # Region 0 mean brand 0 prob = (0.4 + 0.2) / 2 = 0.3
    assert jnp.isclose(share[0, 0, 0], 0.3, atol=1e-5)
    # Region 1 mean brand 1 prob = (0.2 + 0.0) / 2 = 0.1
    assert jnp.isclose(share[0, 1, 1], 0.1, atol=1e-5)


def test_empty_region_returns_zero_share() -> None:
    # Region 2 is empty (no agents assigned); shape-stable under n_regions=3.
    bp = jnp.ones((2, 3, 2), dtype=jnp.float32) * 0.5
    region = jnp.asarray([0, 0, 1], dtype=jnp.int32)
    _, share = aggregate_brand_sales_and_share(bp, region, n_regions=3)
    assert jnp.all(share[:, :, 2] == 0.0)


def test_state_aggregation_shape() -> None:
    T, N, B, R = 4, 6, 2, 2
    a = jnp.full((T, N, B), 0.5, dtype=jnp.float32)
    c = jnp.full((T, N, B), 0.3, dtype=jnp.float32)
    p = jnp.full((T, N, B), 0.2, dtype=jnp.float32)
    region = jnp.zeros((N,), dtype=jnp.int32).at[3:].set(1)
    a_seg, c_seg, p_seg = aggregate_state_to_segment(a, c, p, region, n_regions=R)
    assert a_seg.shape == (T, B, R)
    assert c_seg.shape == (T, B, R)
    assert p_seg.shape == (T, B, R)


def test_state_aggregation_produces_region_means() -> None:
    """Each region's mean should equal the arithmetic mean of constituent agents."""
    R = 2
    # agents 0, 1 in region 0 with A=0.2, 0.4 -> mean 0.3
    # agents 2, 3 in region 1 with A=0.6, 0.8 -> mean 0.7
    a = jnp.asarray([[[0.2], [0.4], [0.6], [0.8]]], dtype=jnp.float32)
    zeros = jnp.zeros_like(a)
    region = jnp.asarray([0, 0, 1, 1], dtype=jnp.int32)
    a_seg, _, _ = aggregate_state_to_segment(a, zeros, zeros, region, n_regions=R)
    assert jnp.isclose(a_seg[0, 0, 0], 0.3, atol=1e-5)
    assert jnp.isclose(a_seg[0, 0, 1], 0.7, atol=1e-5)


def test_all_agents_one_region_matches_global_mean() -> None:
    """Degenerate case: every agent in region 0, R=1."""
    T, N, B = 2, 5, 3
    a = jnp.arange(T * N * B, dtype=jnp.float32).reshape(T, N, B)
    zeros = jnp.zeros_like(a)
    region = jnp.zeros((N,), dtype=jnp.int32)
    a_seg, _, _ = aggregate_state_to_segment(a, zeros, zeros, region, n_regions=1)
    expected = jnp.mean(a, axis=1)             # [T B]
    assert jnp.allclose(a_seg[:, :, 0], expected, atol=1e-5)


def test_sales_per_region_sum_matches_brand_prob_per_region() -> None:
    """sum_B sales[t, b, r] == sum_{n in r} sum_B bp[t, n, b]."""
    T, N, B, R = 2, 5, 2, 2
    bp = jnp.full((T, N, B), 0.1, dtype=jnp.float32)
    region = jnp.asarray([0, 0, 1, 1, 1], dtype=jnp.int32)
    sales, _ = aggregate_brand_sales_and_share(bp, region, n_regions=R)
    total_per_region = jnp.sum(sales, axis=1)   # [T R]
    # region 0: 2 agents * B brands * 0.1 = 0.4
    assert jnp.allclose(total_per_region[:, 0], 0.4, atol=1e-5)
    # region 1: 3 agents * B brands * 0.1 = 0.6
    assert jnp.allclose(total_per_region[:, 1], 0.6, atol=1e-5)
