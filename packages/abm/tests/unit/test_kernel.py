"""End-to-end kernel tests: shape, determinism, conservation, autodiff."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from abm.kernel.kernel import run_kernel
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

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _cfg(T: int = 6, B: int = 2, R: int = 1, K: int = 2, N: int = 5, M: int = 1) -> KernelConfig:
    return KernelConfig(
        horizon=T,
        time_step="week",
        n_brands=B,
        n_regions=R,
        n_products=1,
        n_channels=K,
        n_agents=N,
        n_macro=M,
        brand_names=tuple(f"brand_{i}" for i in range(B)),
        region_names=tuple(f"r_{i}" for i in range(R)),
        product_names=("default",),
        channel_names=tuple(f"ch_{i}" for i in range(K)),
    )


def _inputs(cfg: KernelConfig, spend_value: float = 1.0) -> KernelInputs:
    T, B, R, K, N, M = (
        cfg.horizon,
        cfg.n_brands,
        cfg.n_regions,
        cfg.n_channels,
        cfg.n_agents,
        cfg.n_macro,
    )
    return KernelInputs(
        media_spend=jnp.full((T, B, R, K), spend_value, dtype=jnp.float32),
        pricing=jnp.ones((T, B, R), dtype=jnp.float32),
        external_factors=jnp.zeros((T, M), dtype=jnp.float32),
        agent_region_idx=jnp.zeros((N,), dtype=jnp.int32),
        agent_segment_idx=jnp.zeros((N,), dtype=jnp.int32),
        agent_channel_prefs=jnp.ones((N, K), dtype=jnp.float32) / K,
        agent_brand_affinity=jnp.ones((N, B), dtype=jnp.float32) / B,
    )


def _params(cfg: KernelConfig) -> Params:
    B, R, K, M = cfg.n_brands, cfg.n_regions, cfg.n_channels, cfg.n_macro
    return Params(
        state=StateParams(
            awareness_decay=jnp.asarray(0.6, dtype=jnp.float32),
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


# ---------------------------------------------------------------------------
# Shape + contract
# ---------------------------------------------------------------------------


def test_kernel_end_to_end_shapes() -> None:
    cfg = _cfg()
    out = run_kernel(cfg, _inputs(cfg), _params(cfg), jax.random.PRNGKey(0))
    assert isinstance(out, KernelOutput)
    T, B, R, K = cfg.horizon, cfg.n_brands, cfg.n_regions, cfg.n_channels
    assert out.brand_sales.shape == (T, B, R)
    assert out.share.shape == (T, B, R)
    assert out.awareness_segment.shape == (T, B, R)
    assert out.consideration_segment.shape == (T, B, R)
    assert out.purchase_intent_segment.shape == (T, B, R)
    assert out.exposure_adstocked.shape == (T, B, R, K)


def test_kernel_is_deterministic_given_key() -> None:
    cfg = _cfg()
    inputs, params = _inputs(cfg), _params(cfg)
    out1 = run_kernel(cfg, inputs, params, jax.random.PRNGKey(42))
    out2 = run_kernel(cfg, inputs, params, jax.random.PRNGKey(42))
    assert jnp.array_equal(out1.brand_sales, out2.brand_sales)
    assert jnp.array_equal(out1.share, out2.share)
    assert jnp.array_equal(out1.purchase_intent_segment, out2.purchase_intent_segment)


# ---------------------------------------------------------------------------
# Conservation and monotonicity
# ---------------------------------------------------------------------------


def test_share_within_unit_interval() -> None:
    cfg = _cfg()
    out = run_kernel(cfg, _inputs(cfg), _params(cfg), jax.random.PRNGKey(0))
    assert jnp.all(out.share >= 0.0)
    assert jnp.all(out.share <= 1.0)


def test_state_within_unit_interval() -> None:
    cfg = _cfg()
    out = run_kernel(cfg, _inputs(cfg), _params(cfg), jax.random.PRNGKey(0))
    for s in (out.awareness_segment, out.consideration_segment, out.purchase_intent_segment):
        assert jnp.all(s >= 0.0)
        assert jnp.all(s <= 1.0)


def test_monotone_in_spend() -> None:
    """Doubling spend must not decrease any channel's adstocked exposure."""
    cfg = _cfg(T=8, N=4)
    lo = run_kernel(cfg, _inputs(cfg, spend_value=0.5), _params(cfg), jax.random.PRNGKey(0))
    hi = run_kernel(cfg, _inputs(cfg, spend_value=5.0), _params(cfg), jax.random.PRNGKey(0))
    assert jnp.all(hi.exposure_adstocked >= lo.exposure_adstocked - 1e-6)


def test_zero_spend_produces_zero_exposure() -> None:
    cfg = _cfg()
    out = run_kernel(cfg, _inputs(cfg, spend_value=0.0), _params(cfg), jax.random.PRNGKey(0))
    assert jnp.allclose(out.exposure_adstocked, 0.0)


# ---------------------------------------------------------------------------
# Autodiff (SBI / HM depend on this)
# ---------------------------------------------------------------------------


def test_autodiff_on_media_response_params() -> None:
    """Gradients w.r.t. adstock / Hill / half_sat exist and are finite."""
    cfg = _cfg(T=4, N=3)
    inputs = _inputs(cfg)
    base = _params(cfg)

    def loss(mr: MediaResponseParams) -> jax.Array:
        p = Params(
            state=base.state,
            choice=base.choice,
            media_response=mr,
            hierarchical=base.hierarchical,
            macro_kappa=base.macro_kappa,
        )
        out = run_kernel(cfg, inputs, p, jax.random.PRNGKey(0))
        return jnp.sum(out.brand_sales)

    grads = jax.grad(loss)(base.media_response)
    assert jnp.all(jnp.isfinite(grads.adstock_decay))
    assert jnp.all(jnp.isfinite(grads.hill_shape))
    assert jnp.all(jnp.isfinite(grads.hill_half_sat))


def test_autodiff_on_state_params() -> None:
    cfg = _cfg(T=5, N=3)
    inputs = _inputs(cfg)
    base = _params(cfg)

    def loss(st: StateParams) -> jax.Array:
        p = Params(
            state=st,
            choice=base.choice,
            media_response=base.media_response,
            hierarchical=base.hierarchical,
            macro_kappa=base.macro_kappa,
        )
        out = run_kernel(cfg, inputs, p, jax.random.PRNGKey(0))
        return jnp.sum(out.purchase_intent_segment)

    grads = jax.grad(loss)(base.state)
    assert jnp.isfinite(grads.awareness_decay)
    assert jnp.isfinite(grads.consideration_gain)
    assert jnp.isfinite(grads.purchase_gain)
    assert jnp.isfinite(grads.fatigue_saturation)


# ---------------------------------------------------------------------------
# Multi-seed via vmap over key axis
# ---------------------------------------------------------------------------


def test_vmap_over_keys_returns_batched_output() -> None:
    cfg = _cfg(T=4, N=3)
    inputs, params = _inputs(cfg), _params(cfg)
    keys = jax.random.split(jax.random.PRNGKey(0), 5)
    batched = jax.vmap(lambda k: run_kernel(cfg, inputs, params, k))(keys)
    assert batched.brand_sales.shape == (5, cfg.horizon, cfg.n_brands, cfg.n_regions)


# ---------------------------------------------------------------------------
# Multi-region rollup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("R,N", [(2, 6), (3, 9), (1, 1)])
def test_multi_region_rollup_shape(R: int, N: int) -> None:
    cfg = _cfg(R=R, N=N)
    inputs = _inputs(cfg)
    # reassign half the agents to each region
    region_idx = (jnp.arange(N) % R).astype(jnp.int32)
    inputs = KernelInputs(
        media_spend=inputs.media_spend,
        pricing=inputs.pricing,
        external_factors=inputs.external_factors,
        agent_region_idx=region_idx,
        agent_segment_idx=inputs.agent_segment_idx,
        agent_channel_prefs=inputs.agent_channel_prefs,
        agent_brand_affinity=inputs.agent_brand_affinity,
    )
    out = run_kernel(cfg, inputs, _params(cfg), jax.random.PRNGKey(0))
    assert out.brand_sales.shape == (cfg.horizon, cfg.n_brands, R)
