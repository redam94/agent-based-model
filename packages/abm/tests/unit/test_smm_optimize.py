"""Tests for SMM optimization: param-space bijection, differentiability probe,
single/multi-start optimizer, equifinality card, mini synthetic recovery."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from abm.calibration.smm import (
    ParamSpace,
    SMMConfig,
    assert_full_chain_differentiable,
    calibrate_smm,
    equifinality_card,
    multi_start_calibrate,
    smm_loss_from_moments,
)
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
from abm.observation import project_kernel_output


# ---------------------------------------------------------------------------
# Fixtures (tiny kernel to keep tests fast)
# ---------------------------------------------------------------------------


def _cfg(T: int = 8, B: int = 2, R: int = 1, K: int = 2, N: int = 4, M: int = 1) -> KernelConfig:
    return KernelConfig(
        horizon=T,
        time_step="week",
        n_brands=B,
        n_regions=R,
        n_products=1,
        n_channels=K,
        n_agents=N,
        n_macro=M,
        brand_names=tuple(f"b{i}" for i in range(B)),
        region_names=tuple(f"r{i}" for i in range(R)),
        product_names=("default",),
        channel_names=tuple(f"ch{i}" for i in range(K)),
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
        media_spend=jnp.ones((T, B, R, K)),
        pricing=jnp.ones((T, B, R)),
        external_factors=jnp.zeros((T, M)),
        agent_region_idx=jnp.zeros((N,), dtype=jnp.int32),
        agent_segment_idx=jnp.zeros((N,), dtype=jnp.int32),
        agent_channel_prefs=jnp.ones((N, K)) / K,
        agent_brand_affinity=jnp.ones((N, B)) / B,
    )


def _params(cfg: KernelConfig, *, adstock: float = 0.5, hill_half: float = 1.0) -> Params:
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
            adstock_decay=jnp.full((B, K), adstock),
            hill_shape=jnp.full((B, K), 1.5),
            hill_half_sat=jnp.full((B, K), hill_half),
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
# ParamSpace bijection
# ---------------------------------------------------------------------------


class TestParamSpace:
    def test_dim_matches_parameter_count(self) -> None:
        cfg = _cfg(B=3, R=2, K=2, M=1)
        p = _params(cfg)
        space = ParamSpace.from_template(p)
        # 4 state + 2 choice + 3*3*2 (media BxK, 3 fields) + B+R+2 hier + M macro
        # = 4 + 2 + 3*6 + 3+2+2 + 1 = 4+2+18+7+1 = 32
        expected = 4 + 2 + 3 * (3 * 2) + 3 + 2 + 2 + 1
        assert space.dim == expected

    def test_roundtrip_identity(self) -> None:
        cfg = _cfg()
        p = _params(cfg)
        space = ParamSpace.from_template(p)
        x = space.to_unconstrained(p)
        p2 = space.from_unconstrained(x)
        np.testing.assert_allclose(
            p2.state.awareness_decay, p.state.awareness_decay, rtol=1e-5
        )
        np.testing.assert_allclose(
            p2.media_response.adstock_decay, p.media_response.adstock_decay, rtol=1e-5
        )
        np.testing.assert_allclose(
            p2.media_response.hill_half_sat, p.media_response.hill_half_sat, rtol=1e-5
        )

    def test_unit_leaves_stay_bounded_under_large_step(self) -> None:
        cfg = _cfg()
        p = _params(cfg)
        space = ParamSpace.from_template(p)
        x = space.to_unconstrained(p)
        # Big step in unconstrained space must map back to natural space
        # still in [0, 1) for unit leaves and > 0 for positive leaves.
        x_pushed = x + 50.0
        p_pushed = space.from_unconstrained(x_pushed)
        assert float(p_pushed.state.awareness_decay) < 1.0
        assert bool(jnp.all(p_pushed.media_response.adstock_decay < 1.0))
        assert bool(jnp.all(p_pushed.media_response.hill_half_sat > 0.0))

    def test_positive_leaves_stay_positive_under_large_negative_step(self) -> None:
        cfg = _cfg()
        p = _params(cfg)
        space = ParamSpace.from_template(p)
        x = space.to_unconstrained(p)
        x_pushed = x - 50.0
        p_pushed = space.from_unconstrained(x_pushed)
        assert float(p_pushed.state.consideration_gain) > 0
        assert float(p_pushed.state.fatigue_saturation) > 0
        assert bool(jnp.all(p_pushed.media_response.hill_half_sat > 0))


# ---------------------------------------------------------------------------
# End-to-end differentiability probe
# ---------------------------------------------------------------------------


def _make_sim_fn(cfg: KernelConfig, inputs: KernelInputs, key: jax.Array):
    """Closure: Params → flat simulated moment vector."""

    def sim_fn(p: Params) -> jnp.ndarray:
        out = run_kernel(cfg, inputs, p, key)
        return project_kernel_output(out, cfg).values

    return sim_fn


class TestDifferentiabilityProbe:
    def test_full_chain_has_nonzero_gradient(self) -> None:
        cfg = _cfg()
        inputs = _inputs(cfg)
        p = _params(cfg)
        space = ParamSpace.from_template(p)
        sim = _make_sim_fn(cfg, inputs, jax.random.key(0))
        m_obs = sim(_params(cfg, adstock=0.7, hill_half=1.2))
        w = jnp.ones_like(m_obs)
        x0 = space.to_unconstrained(p)
        loss, grad = assert_full_chain_differentiable(sim, m_obs, w, space, x0)
        assert jnp.isfinite(loss)
        assert jnp.all(jnp.isfinite(grad))
        # Meaningful gradient magnitude
        assert float(jnp.linalg.norm(grad)) > 1e-6

    def test_probe_catches_zero_gradient(self) -> None:
        cfg = _cfg()
        p = _params(cfg)
        space = ParamSpace.from_template(p)

        def bad_sim(_: Params) -> jnp.ndarray:
            # Returns a constant — gradient is identically zero
            return jnp.zeros(
                cfg.horizon * cfg.n_brands * cfg.n_regions * 5, dtype=jnp.float32
            )

        m_obs = bad_sim(p) + 0.1
        w = jnp.ones_like(m_obs)
        x0 = space.to_unconstrained(p)
        with pytest.raises(RuntimeError, match="identically zero"):
            assert_full_chain_differentiable(bad_sim, m_obs, w, space, x0)


# ---------------------------------------------------------------------------
# Single-start optimizer — mini synthetic recovery
# ---------------------------------------------------------------------------


class TestCalibrateSMM:
    def test_decreases_loss(self) -> None:
        cfg = _cfg()
        inputs = _inputs(cfg)
        p_star = _params(cfg, adstock=0.7, hill_half=1.2)
        p_init = _params(cfg, adstock=0.4, hill_half=0.8)
        space = ParamSpace.from_template(p_init)
        sim = _make_sim_fn(cfg, inputs, jax.random.key(0))
        m_obs = sim(p_star)
        w = jnp.ones_like(m_obs)
        x0 = space.to_unconstrained(p_init)
        result = calibrate_smm(
            sim, m_obs, w, space, x0, config=SMMConfig(max_iter=100, lr=5e-2)
        )
        initial_loss = float(result.loss_history[0])
        assert result.loss < initial_loss * 0.5, (
            f"loss did not drop materially: {initial_loss:.4f} -> {result.loss:.4f}"
        )

    def test_recovers_truth_on_synthetic(self) -> None:
        # Mini recovery: kernel is deterministic given a key, so sim(p_star) =
        # m_obs exactly. Starting near truth, Adam should close the gap.
        cfg = _cfg()
        inputs = _inputs(cfg)
        p_star = _params(cfg, adstock=0.7, hill_half=1.2)
        p_init = _params(cfg, adstock=0.6, hill_half=1.0)
        space = ParamSpace.from_template(p_init)
        sim = _make_sim_fn(cfg, inputs, jax.random.key(0))
        m_obs = sim(p_star)
        w = jnp.ones_like(m_obs)
        x0 = space.to_unconstrained(p_init)
        result = calibrate_smm(
            sim, m_obs, w, space, x0, config=SMMConfig(max_iter=300, lr=5e-2)
        )
        # Truth loss is 0; final loss should be close
        assert result.loss < 1e-3, f"final loss {result.loss:.6f} too large"
        # Adstock should have moved from 0.6 toward 0.7
        fitted_adstock = float(result.params.media_response.adstock_decay[0, 0])
        assert abs(fitted_adstock - 0.7) < abs(0.6 - 0.7), (
            f"adstock did not move toward truth: {fitted_adstock:.3f}"
        )


# ---------------------------------------------------------------------------
# Multi-start + equifinality card
# ---------------------------------------------------------------------------


class TestMultiStart:
    def test_runs_n_starts(self) -> None:
        cfg = _cfg()
        inputs = _inputs(cfg)
        p_star = _params(cfg, adstock=0.7, hill_half=1.2)
        p_template = _params(cfg, adstock=0.5, hill_half=1.0)
        space = ParamSpace.from_template(p_template)
        sim = _make_sim_fn(cfg, inputs, jax.random.key(0))
        m_obs = sim(p_star)
        w = jnp.ones_like(m_obs)
        x_template = space.to_unconstrained(p_template)
        result = multi_start_calibrate(
            sim, m_obs, w, space, x_template,
            key=jax.random.key(1),
            n_starts=4,
            perturb_scale=0.3,
            config=SMMConfig(max_iter=60, lr=5e-2),
        )
        assert len(result.runs) == 4
        assert result.best_loss == min(r.loss for r in result.runs)

    def test_equifinality_card_groups_nearby_endpoints(self) -> None:
        cfg = _cfg()
        inputs = _inputs(cfg)
        p_star = _params(cfg, adstock=0.6, hill_half=1.0)
        space = ParamSpace.from_template(p_star)
        sim = _make_sim_fn(cfg, inputs, jax.random.key(0))
        m_obs = sim(p_star)
        w = jnp.ones_like(m_obs)
        x_star = space.to_unconstrained(p_star)
        result = multi_start_calibrate(
            sim, m_obs, w, space, x_star,
            key=jax.random.key(2),
            n_starts=6,
            perturb_scale=0.2,
            config=SMMConfig(max_iter=100, lr=5e-2),
        )
        clusters = equifinality_card(result, space, loss_tol=0.5)
        # At least one cluster; cluster sizes sum to n_runs
        assert len(clusters) >= 1
        assert sum(c.n_runs for c in clusters) == len(result.runs)
        # Cluster with best loss first
        assert clusters[0].loss_min == result.best_loss
        # Each cluster has a param_mean as a real Params instance
        assert clusters[0].param_mean.media_response.adstock_decay.shape == (
            cfg.n_brands,
            cfg.n_channels,
        )
