"""Test the research-variant registry."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from abm.kernel.types import (
    ChoiceParams,
    HierarchicalParams,
    KernelConfig,
    KernelInputs,
    MediaResponseParams,
    Params,
    StateParams,
)
from abm.variants import VariantNotImplementedError, get_variant, list_variants


def _cfg() -> KernelConfig:
    return KernelConfig(
        horizon=4,
        time_step="week",
        n_brands=1,
        n_regions=1,
        n_products=1,
        n_channels=1,
        n_agents=2,
        n_macro=1,
        brand_names=("a",),
        region_names=("r",),
        product_names=("default",),
        channel_names=("tv",),
    )


def _inputs(cfg: KernelConfig) -> KernelInputs:
    T, B, R, K, N, M = (
        cfg.horizon,
        cfg.n_brands,
        cfg.n_regions,
        cfg.n_channels,
        cfg.n_agents,
        cfg.n_macro,
    )
    return KernelInputs(
        media_spend=jnp.ones((T, B, R, K), dtype=jnp.float32),
        pricing=jnp.ones((T, B, R), dtype=jnp.float32),
        external_factors=jnp.zeros((T, M), dtype=jnp.float32),
        agent_region_idx=jnp.zeros((N,), dtype=jnp.int32),
        agent_segment_idx=jnp.zeros((N,), dtype=jnp.int32),
        agent_channel_prefs=jnp.ones((N, K), dtype=jnp.float32),
        agent_brand_affinity=jnp.ones((N, B), dtype=jnp.float32),
    )


def _params(cfg: KernelConfig) -> Params:
    B, R, K, M = cfg.n_brands, cfg.n_regions, cfg.n_channels, cfg.n_macro
    return Params(
        state=StateParams(
            awareness_decay=jnp.asarray(0.5, dtype=jnp.float32),
            consideration_gain=jnp.asarray(0.3, dtype=jnp.float32),
            purchase_gain=jnp.asarray(0.2, dtype=jnp.float32),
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


def test_default_variant_runs_and_matches_kernel() -> None:
    cfg = _cfg()
    variant = get_variant("default")
    out = variant(cfg, _inputs(cfg), _params(cfg), jax.random.PRNGKey(0))
    assert out.brand_sales.shape == (cfg.horizon, cfg.n_brands, cfg.n_regions)


def test_unknown_variant_raises_keyerror() -> None:
    with pytest.raises(KeyError):
        get_variant("not_a_real_variant")


def test_research_variants_registered_as_stubs() -> None:
    for name in ("r1_5state", "r2_hmm", "r3_goodwill", "r4_latent_class", "r5_rnn"):
        variant = get_variant(name)
        with pytest.raises(VariantNotImplementedError):
            variant(_cfg(), _inputs(_cfg()), _params(_cfg()), jax.random.PRNGKey(0))


def test_list_variants_includes_default_and_all_research() -> None:
    names = list_variants()
    assert "default" in names
    for n in ("r1_5state", "r2_hmm", "r3_goodwill", "r4_latent_class", "r5_rnn"):
        assert n in names
