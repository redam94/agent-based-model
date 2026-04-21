"""Kernel invariants via Hypothesis (T4.1-T4.4).

These check properties that *must* hold regardless of parameter values -- if
any of them fires, it's a kernel bug we want to fix before building PPC or
coverage on top. They live here (property/), not in unit/, because the
signal is different: unit tests verify specific values, property tests
verify invariants across an input space.
"""

from __future__ import annotations

import hashlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from abm.kernel.kernel import run_kernel
from abm.kernel.types import (
    ChoiceParams,
    HierarchicalParams,
    KernelConfig,
    KernelInputs,
    MediaResponseParams,
    Params,
    StateParams,
)
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


def _cfg(T: int = 4, B: int = 2, R: int = 1, K: int = 2, N: int = 3, M: int = 1) -> KernelConfig:
    return KernelConfig(
        horizon=T, time_step="week",
        n_brands=B, n_regions=R, n_products=1, n_channels=K,
        n_agents=N, n_macro=M,
        brand_names=tuple(f"b{i}" for i in range(B)),
        region_names=tuple(f"r{i}" for i in range(R)),
        product_names=("default",),
        channel_names=tuple(f"ch{i}" for i in range(K)),
    )


def _default_inputs(cfg: KernelConfig, spend_scalar: float = 1.0) -> KernelInputs:
    T, B, R, K, N, M = (
        cfg.horizon, cfg.n_brands, cfg.n_regions, cfg.n_channels, cfg.n_agents, cfg.n_macro
    )
    return KernelInputs(
        media_spend=jnp.full((T, B, R, K), spend_scalar),
        pricing=jnp.ones((T, B, R)),
        external_factors=jnp.zeros((T, M)),
        agent_region_idx=jnp.zeros((N,), dtype=jnp.int32),
        agent_segment_idx=jnp.zeros((N,), dtype=jnp.int32),
        agent_channel_prefs=jnp.ones((N, K)) / K,
        agent_brand_affinity=jnp.ones((N, B)) / B,
    )


def _default_params(cfg: KernelConfig) -> Params:
    B, R, K, M = cfg.n_brands, cfg.n_regions, cfg.n_channels, cfg.n_macro
    return Params(
        state=StateParams(
            awareness_decay=jnp.asarray(0.6),
            consideration_gain=jnp.asarray(0.4),
            purchase_gain=jnp.asarray(0.3),
            fatigue_saturation=jnp.asarray(1.0),
        ),
        choice=ChoiceParams(
            mnl_scale=jnp.asarray(1.0),
            outside_option_intercept=jnp.asarray(0.0),
        ),
        media_response=MediaResponseParams(
            adstock_decay=jnp.full((B, K), 0.5),
            hill_shape=jnp.full((B, K), 1.5),
            hill_half_sat=jnp.full((B, K), 1.0),
        ),
        hierarchical=HierarchicalParams(
            purchase_gain_brand_offset=jnp.zeros((B,)),
            purchase_gain_region_offset=jnp.zeros((R,)),
            purchase_gain_brand_pool_sd=jnp.asarray(0.1),
            purchase_gain_region_pool_sd=jnp.asarray(0.1),
        ),
        macro_kappa=jnp.zeros((M,)),
    )


# ---------------------------------------------------------------------------
# T4.1: Conservation (share sums in [0, 1] along brand axis)
# ---------------------------------------------------------------------------


class TestConservation:
    @given(seed=st.integers(min_value=0, max_value=10_000))
    @settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_share_sums_bounded_by_one(self, seed: int) -> None:
        cfg = _cfg()
        out = run_kernel(cfg, _default_inputs(cfg), _default_params(cfg), jax.random.key(seed))
        share_sum = np.asarray(out.share.sum(axis=1))  # (T, R)
        assert np.all(share_sum >= -1e-5)
        assert np.all(share_sum <= 1.0 + 1e-5)

    @given(seed=st.integers(min_value=0, max_value=10_000))
    @settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_funnel_states_stay_bounded(self, seed: int) -> None:
        cfg = _cfg()
        out = run_kernel(cfg, _default_inputs(cfg), _default_params(cfg), jax.random.key(seed))
        for arr in (out.awareness_segment, out.consideration_segment, out.purchase_intent_segment):
            a = np.asarray(arr)
            assert np.all(a >= -1e-5)
            assert np.all(a <= 1.0 + 1e-5)


# ---------------------------------------------------------------------------
# T4.2: Monotonicity -- doubling single-channel spend increases adstocked
# exposure for that brand/channel
# ---------------------------------------------------------------------------


class TestMonotonicity:
    @given(
        brand=st.integers(min_value=0, max_value=1),
        channel=st.integers(min_value=0, max_value=1),
    )
    @settings(max_examples=8, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_doubling_spend_raises_exposure(self, brand: int, channel: int) -> None:
        cfg = _cfg()
        inputs = _default_inputs(cfg, spend_scalar=1.0)
        params = _default_params(cfg)

        # Baseline
        out_a = run_kernel(cfg, inputs, params, jax.random.key(0))
        # Doubled in this brand/channel only
        multiplier = jnp.ones_like(inputs.media_spend).at[:, brand, :, channel].set(2.0)
        inputs_b = KernelInputs(
            media_spend=inputs.media_spend * multiplier,
            pricing=inputs.pricing,
            external_factors=inputs.external_factors,
            agent_region_idx=inputs.agent_region_idx,
            agent_segment_idx=inputs.agent_segment_idx,
            agent_channel_prefs=inputs.agent_channel_prefs,
            agent_brand_affinity=inputs.agent_brand_affinity,
        )
        out_b = run_kernel(cfg, inputs_b, params, jax.random.key(0))
        # Exposure for (brand, channel) after Hill is monotonically non-decreasing
        # in spend. We check summed-over-time effective exposure.
        e_a = float(out_a.exposure_adstocked[:, brand, :, channel].sum())
        e_b = float(out_b.exposure_adstocked[:, brand, :, channel].sum())
        assert e_b >= e_a - 1e-6, f"exposure decreased under doubled spend: {e_a} -> {e_b}"


# ---------------------------------------------------------------------------
# T4.3: Edge cases -- zero spend, single agent, single period
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_zero_spend_produces_finite_output(self) -> None:
        cfg = _cfg()
        inputs = _default_inputs(cfg, spend_scalar=0.0)
        out = run_kernel(cfg, inputs, _default_params(cfg), jax.random.key(0))
        # Every output array must be finite
        for arr in (
            out.brand_sales, out.share, out.awareness_segment,
            out.consideration_segment, out.purchase_intent_segment,
            out.exposure_adstocked,
        ):
            assert bool(jnp.all(jnp.isfinite(arr)))
        # With zero spend, adstocked exposure is near zero (kernel applies
        # a tiny numerical floor inside Hill to avoid division issues).
        assert float(jnp.abs(out.exposure_adstocked).max()) < 1e-10

    def test_single_agent(self) -> None:
        cfg = _cfg(N=1)
        out = run_kernel(cfg, _default_inputs(cfg), _default_params(cfg), jax.random.key(0))
        assert out.brand_sales.shape == (cfg.horizon, cfg.n_brands, cfg.n_regions)
        assert bool(jnp.all(jnp.isfinite(out.brand_sales)))

    def test_single_period(self) -> None:
        cfg = _cfg(T=1)
        out = run_kernel(cfg, _default_inputs(cfg), _default_params(cfg), jax.random.key(0))
        assert out.brand_sales.shape[0] == 1
        assert bool(jnp.all(jnp.isfinite(out.brand_sales)))

    def test_degenerate_prices_still_finite(self) -> None:
        cfg = _cfg()
        inputs = _default_inputs(cfg)
        # All brands priced the same (no price differentiation)
        inputs_flat = KernelInputs(
            media_spend=inputs.media_spend,
            pricing=jnp.ones_like(inputs.pricing) * 5.0,
            external_factors=inputs.external_factors,
            agent_region_idx=inputs.agent_region_idx,
            agent_segment_idx=inputs.agent_segment_idx,
            agent_channel_prefs=inputs.agent_channel_prefs,
            agent_brand_affinity=inputs.agent_brand_affinity,
        )
        out = run_kernel(cfg, inputs_flat, _default_params(cfg), jax.random.key(0))
        assert bool(jnp.all(jnp.isfinite(out.share)))


# ---------------------------------------------------------------------------
# T4.4: Byte-stable output for fixed key on a tiny dataset
# ---------------------------------------------------------------------------


class TestByteStability:
    def test_repeat_run_bit_identical(self) -> None:
        cfg = _cfg(T=2, B=2, R=1, K=2, N=2, M=1)
        inputs = _default_inputs(cfg)
        params = _default_params(cfg)
        key = jax.random.key(7)

        def hash_output(out) -> str:
            h = hashlib.sha256()
            for arr in (
                out.brand_sales, out.share, out.awareness_segment,
                out.consideration_segment, out.purchase_intent_segment,
                out.exposure_adstocked,
            ):
                h.update(np.asarray(arr, dtype=np.float32).tobytes())
            return h.hexdigest()

        a = run_kernel(cfg, inputs, params, key)
        b = run_kernel(cfg, inputs, params, key)
        assert hash_output(a) == hash_output(b)
