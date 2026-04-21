"""Smoke tests on kernel types: construct, pytree-flatten, shape-check."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from abm.kernel.types import (
    ChoiceParams,
    HierarchicalParams,
    KernelConfig,
    KernelInputs,
    KernelOutput,
    MediaResponseParams,
    Params,
    StateParams,
)


@pytest.fixture
def tiny_cfg() -> KernelConfig:
    return KernelConfig(
        horizon=4,
        time_step="week",
        n_brands=2,
        n_regions=1,
        n_products=1,
        n_channels=3,
        n_agents=8,
        n_macro=1,
        brand_names=("brand_a", "brand_b"),
        region_names=("national",),
        product_names=("default",),
        channel_names=("tv", "digital", "print"),
    )


@pytest.fixture
def tiny_inputs(tiny_cfg: KernelConfig) -> KernelInputs:
    T, B, R, K, N, M = (
        tiny_cfg.horizon,
        tiny_cfg.n_brands,
        tiny_cfg.n_regions,
        tiny_cfg.n_channels,
        tiny_cfg.n_agents,
        tiny_cfg.n_macro,
    )
    return KernelInputs(
        media_spend=jnp.zeros((T, B, R, K), dtype=jnp.float32),
        pricing=jnp.ones((T, B, R), dtype=jnp.float32),
        external_factors=jnp.zeros((T, M), dtype=jnp.float32),
        agent_region_idx=jnp.zeros((N,), dtype=jnp.int32),
        agent_segment_idx=jnp.zeros((N,), dtype=jnp.int32),
        agent_channel_prefs=jnp.ones((N, K), dtype=jnp.float32) / K,
        agent_brand_affinity=jnp.ones((N, B), dtype=jnp.float32) / B,
    )


@pytest.fixture
def tiny_params(tiny_cfg: KernelConfig) -> Params:
    B, R, K, M = tiny_cfg.n_brands, tiny_cfg.n_regions, tiny_cfg.n_channels, tiny_cfg.n_macro
    return Params(
        state=StateParams(
            awareness_decay=jnp.asarray(0.7, dtype=jnp.float32),
            consideration_gain=jnp.asarray(0.4, dtype=jnp.float32),
            purchase_gain=jnp.asarray(0.3, dtype=jnp.float32),
            fatigue_saturation=jnp.asarray(1.0, dtype=jnp.float32),
        ),
        choice=ChoiceParams(
            mnl_scale=jnp.asarray(1.0, dtype=jnp.float32),
            outside_option_intercept=jnp.asarray(0.0, dtype=jnp.float32),
        ),
        media_response=MediaResponseParams(
            adstock_decay=jnp.full((B, K), 0.5, dtype=jnp.float32),
            hill_shape=jnp.full((B, K), 1.5, dtype=jnp.float32),
            hill_half_sat=jnp.full((B, K), 1.0, dtype=jnp.float32),
        ),
        hierarchical=HierarchicalParams(
            purchase_gain_brand_offset=jnp.zeros((B,), dtype=jnp.float32),
            purchase_gain_region_offset=jnp.zeros((R,), dtype=jnp.float32),
            purchase_gain_brand_pool_sd=jnp.asarray(0.1, dtype=jnp.float32),
            purchase_gain_region_pool_sd=jnp.asarray(0.1, dtype=jnp.float32),
        ),
        macro_kappa=jnp.zeros((M,), dtype=jnp.float32),
    )


def test_construction(
    tiny_cfg: KernelConfig, tiny_inputs: KernelInputs, tiny_params: Params
) -> None:
    assert tiny_cfg.n_brands == 2
    assert tiny_inputs.media_spend.shape == (4, 2, 1, 3)
    assert tiny_params.media_response.adstock_decay.shape == (2, 3)


def test_params_is_pytree(tiny_params: Params) -> None:
    """grad walks the Params tree; every leaf is a float array."""
    leaves = jax.tree_util.tree_leaves(tiny_params)
    assert len(leaves) > 0
    for leaf in leaves:
        assert jnp.issubdtype(leaf.dtype, jnp.floating), f"non-float leaf: {leaf.dtype}"


def test_params_grad_smoke(tiny_params: Params) -> None:
    """A scalar function of Params produces gradients with matching pytree structure."""

    def scalar_fn(p: Params) -> jax.Array:
        return (
            jnp.sum(p.media_response.adstock_decay**2)
            + p.state.awareness_decay**2
            + jnp.sum(p.hierarchical.purchase_gain_brand_offset**2)
        )

    grads = jax.grad(scalar_fn)(tiny_params)
    assert grads.media_response.adstock_decay.shape == tiny_params.media_response.adstock_decay.shape
    assert grads.state.awareness_decay.shape == ()


def test_output_shapes(tiny_cfg: KernelConfig) -> None:
    """Build a KernelOutput with the right shapes and confirm."""
    T, B, R, K = tiny_cfg.horizon, tiny_cfg.n_brands, tiny_cfg.n_regions, tiny_cfg.n_channels
    out = KernelOutput(
        brand_sales=jnp.zeros((T, B, R), dtype=jnp.float32),
        share=jnp.zeros((T, B, R), dtype=jnp.float32),
        awareness_segment=jnp.zeros((T, B, R), dtype=jnp.float32),
        consideration_segment=jnp.zeros((T, B, R), dtype=jnp.float32),
        purchase_intent_segment=jnp.zeros((T, B, R), dtype=jnp.float32),
        exposure_adstocked=jnp.zeros((T, B, R, K), dtype=jnp.float32),
    )
    assert out.share.shape == (T, B, R)
    assert out.exposure_adstocked.shape == (T, B, R, K)


def test_degenerate_axes_shape_stable(tiny_cfg: KernelConfig) -> None:
    """National-only, single-product datasets still carry R=1, P=1."""
    assert tiny_cfg.n_regions == 1
    assert tiny_cfg.n_products == 1
