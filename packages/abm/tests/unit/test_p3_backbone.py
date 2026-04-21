"""Consolidated tests for the P3 backbone: T3.11, T3.14, T3.16, T3.17, T3.18,
T3.21, T3.22, T3.9, T3.23-T3.25, T3.31."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from abm.calibration.hm import (
    HMWaveConfig,
    VarianceBudget,
    fit_rbf_gp,
    implausibility,
    retain_nroy,
    run_hm_waves,
)
from abm.calibration.identifiability import (
    hansen_j_report,
    moment_sensitivity_report,
    profile_smm,
    redundancy_prune_report,
)
from abm.calibration.priors import (
    check_prior_predictive,
    literature_priors,
    media_response_defaults,
)
from abm.calibration.sbi import (
    fake_well_calibrated_posterior,
    sbc_uniformity,
    tarp_coverage,
)
from abm.calibration.smm import (
    ParamSpace,
    huber_rho,
    smm_loss_from_moments,
    smm_loss_huber,
)
from abm.io.panel_weights import (
    apply_panel_weights_to_funnel,
    weighted_proportion,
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
# Shared fixtures
# ---------------------------------------------------------------------------


def _cfg(T: int = 6, B: int = 2, R: int = 1, K: int = 2, N: int = 4, M: int = 1) -> KernelConfig:
    return KernelConfig(
        horizon=T, time_step="week",
        n_brands=B, n_regions=R, n_products=1, n_channels=K,
        n_agents=N, n_macro=M,
        brand_names=tuple(f"b{i}" for i in range(B)),
        region_names=tuple(f"r{i}" for i in range(R)),
        product_names=("default",),
        channel_names=tuple(f"ch{i}" for i in range(K)),
    )


def _inputs(cfg: KernelConfig) -> KernelInputs:
    T, B, R, K, N, M = cfg.horizon, cfg.n_brands, cfg.n_regions, cfg.n_channels, cfg.n_agents, cfg.n_macro
    return KernelInputs(
        media_spend=jnp.ones((T, B, R, K)),
        pricing=jnp.ones((T, B, R)),
        external_factors=jnp.zeros((T, M)),
        agent_region_idx=jnp.zeros((N,), dtype=jnp.int32),
        agent_segment_idx=jnp.zeros((N,), dtype=jnp.int32),
        agent_channel_prefs=jnp.ones((N, K)) / K,
        agent_brand_affinity=jnp.ones((N, B)) / B,
    )


def _params(cfg: KernelConfig) -> Params:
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
# T3.11: Huber loss
# ---------------------------------------------------------------------------


class TestHuber:
    def test_rho_quadratic_inside_delta(self) -> None:
        u = jnp.array([0.0, 0.1, -0.5])
        v = huber_rho(u, delta=1.0)
        np.testing.assert_allclose(v, 0.5 * u * u, rtol=1e-6)

    def test_rho_linear_outside_delta(self) -> None:
        u = jnp.array([2.0, -3.0])
        v = huber_rho(u, delta=1.0)
        expected = 1.0 * (jnp.abs(u) - 0.5)
        np.testing.assert_allclose(v, expected, rtol=1e-6)

    def test_huber_less_than_l2_on_outliers(self) -> None:
        m_sim = jnp.array([0.0, 0.0, 0.0, 0.0])
        m_obs = jnp.array([0.1, 0.1, 0.1, 10.0])  # last is an outlier
        w = jnp.ones(4)
        l2 = float(smm_loss_from_moments(m_sim, m_obs, w))
        lh = float(smm_loss_huber(m_sim, m_obs, w, delta=1.0))
        assert lh < l2


# ---------------------------------------------------------------------------
# T3.14, T3.16, T3.17
# ---------------------------------------------------------------------------


class TestScreens:
    def test_sensitivity_drops_flat_moments(self) -> None:
        rng = np.random.default_rng(0)
        J = rng.normal(size=(20, 5))
        J[3:6, :] = 0.0  # three dead moments
        sigma = np.ones(20)
        rep = moment_sensitivity_report(jnp.asarray(J), jnp.asarray(sigma), threshold=0.1)
        assert rep.n_dropped == 3
        assert not bool(rep.keep_mask[3])
        assert not bool(rep.keep_mask[4])

    def test_redundancy_collapses_correlated(self) -> None:
        rng = np.random.default_rng(1)
        J = rng.normal(size=(10, 4))
        J[2] = J[1] * 1.001  # duplicate
        J[5] = J[4]            # duplicate
        sigma = np.ones(10)
        rep = redundancy_prune_report(jnp.asarray(J), jnp.asarray(sigma), cosine_threshold=0.99)
        assert rep.n_dropped >= 2

    def test_hansen_j_dof_and_pvalue(self) -> None:
        g = jnp.array([0.1, 0.2, -0.1, 0.0])
        w = jnp.ones(4)
        rep = hansen_j_report(g, w, n_effective=100, d_theta=2)
        assert rep.dof == 2
        assert rep.p_value is not None
        assert 0.0 <= rep.p_value <= 1.0

    def test_hansen_j_underidentified_returns_none_pvalue(self) -> None:
        g = jnp.array([0.1, 0.2])
        w = jnp.ones(2)
        rep = hansen_j_report(g, w, n_effective=100, d_theta=4)
        assert rep.dof < 0 or rep.dof == 0
        assert rep.p_value is None


# ---------------------------------------------------------------------------
# T3.18: Profile SMM
# ---------------------------------------------------------------------------


class TestProfileSMM:
    def test_profile_runs_end_to_end(self) -> None:
        cfg = _cfg()
        inputs = _inputs(cfg)
        p = _params(cfg)
        space = ParamSpace.from_template(p)
        key = jax.random.key(0)

        def sim(pp: Params) -> jnp.ndarray:
            out = run_kernel(cfg, inputs, pp, key)
            return project_kernel_output(out, cfg).values

        x_hat = space.to_unconstrained(p)
        m_obs = sim(p)
        w = jnp.ones_like(m_obs)
        # Profile just one coordinate with a short grid and few inner iters
        from abm.calibration.identifiability import ProfileConfig

        res = profile_smm(
            sim, m_obs, w, space, x_hat, parameter_index=0,
            grid_size=5, grid_half_width=1.0,
            config=ProfileConfig(inner_max_iter=10, inner_lr=5e-2),
        )
        assert res.grid.shape == (5,)
        assert res.loss.shape == (5,)
        # Losses finite and non-negative across the grid
        assert bool(jnp.all(jnp.isfinite(res.loss)))
        assert bool(jnp.all(res.loss >= 0))
        # Profile at the nominal point should be at least competitive --
        # within a factor of 3 of the grid min (inner Adam with 10 iters
        # is not fully converged, so tight equality isn't a useful check).
        center_idx = 2
        assert float(res.loss[center_idx]) <= 3.0 * float(res.loss.min()) + 1e-6


# ---------------------------------------------------------------------------
# T3.21: Literature priors
# ---------------------------------------------------------------------------


class TestLiteraturePriors:
    def test_media_defaults_populates_all_channels(self) -> None:
        channels = ("tv", "digital", "print")
        mr = media_response_defaults(channels)
        assert set(mr.adstock_decay) == set(channels)
        assert set(mr.hill_shape) == set(channels)
        assert set(mr.hill_half_sat) == set(channels)

    def test_literature_priors_full_bundle(self) -> None:
        p = literature_priors(("tv", "digital"))
        # Beta priors on state params
        assert p.state.awareness_decay.kind == "beta"
        # LogNormal on mnl_scale
        assert p.choice.mnl_scale.kind == "lognormal"
        # All channels populated
        assert set(p.media_response.adstock_decay) == {"tv", "digital"}


# ---------------------------------------------------------------------------
# T3.22: Prior-predictive — includes the advisor-requested bad-prior test
# ---------------------------------------------------------------------------


class TestPriorPredictive:
    def _sim_factory(self, cfg, inputs):
        key = jax.random.key(0)

        def sim(pp: Params) -> jnp.ndarray:
            out = run_kernel(cfg, inputs, pp, key)
            return project_kernel_output(out, cfg).values

        return sim

    def test_literature_priors_envelope_brackets_self_simulated(self) -> None:
        cfg = _cfg()
        inputs = _inputs(cfg)
        p = _params(cfg)
        sim = self._sim_factory(cfg, inputs)
        m_obs = sim(p)
        priors = literature_priors(cfg.channel_names)
        rep = check_prior_predictive(
            priors, sim, m_obs, cfg=cfg, key=jax.random.key(1), n_draws=40,
        )
        # With literature priors and observed from a typical params draw the
        # prior should bracket most moments — allow a small fraction outside
        # for tail effects but require the check doesn't catastrophically fail.
        assert rep.n_out <= m_obs.shape[0] * 0.2

    def test_bad_prior_fails_fast(self) -> None:
        # Advisor: confirm the check catches a deliberately bad prior.
        # Strategy: construct observations far outside what any prior draw
        # will produce by inflating m_obs by a huge factor.
        cfg = _cfg()
        inputs = _inputs(cfg)
        p = _params(cfg)
        sim = self._sim_factory(cfg, inputs)
        m_obs = sim(p) * 100.0  # out-of-envelope
        priors = literature_priors(cfg.channel_names)
        rep = check_prior_predictive(
            priors, sim, m_obs, cfg=cfg, key=jax.random.key(2), n_draws=30,
        )
        assert not rep.passed
        assert rep.n_out > 0
        assert "FAILED" in rep.summary


# ---------------------------------------------------------------------------
# T3.9: Panel post-stratification
# ---------------------------------------------------------------------------


class TestPanelWeights:
    def test_weighted_proportion_kish_n(self) -> None:
        y = np.array([1, 0, 1, 0, 1])
        w = np.array([2.0, 2.0, 1.0, 1.0, 1.0])
        wp = weighted_proportion(y, w)
        assert wp.weighted_p == pytest.approx((2 + 1 + 1) / 7)
        # Equal weights would give n_eff = N; unequal reduces it
        assert wp.effective_n < len(y)
        assert wp.effective_n > 0

    def test_apply_panel_weights_to_funnel_adjusts_n_panel(self) -> None:
        funnel = pd.DataFrame({
            "period": [0, 0], "brand": ["a", "b"], "region": ["r0", "r0"],
            "state_var": ["awareness", "awareness"], "value": [0.3, 0.4],
            "n_panel": [1000, 1000],
        })
        weights = pd.DataFrame({
            "region": ["r0", "r0"],
            "segment": ["x", "y"],
            "weight": [2.0, 1.0],
        })
        out = apply_panel_weights_to_funnel(funnel, weights)
        # n_panel should reduce (unequal weights lose efficiency)
        assert (out["n_panel"] < 1000).all()


# ---------------------------------------------------------------------------
# T3.23, T3.24, T3.25
# ---------------------------------------------------------------------------


class TestHistoryMatching:
    def test_implausibility_formula(self) -> None:
        m_sim = jnp.array([[1.0, 2.0], [0.9, 2.1]])
        m_obs = jnp.array([1.0, 2.0])
        budget = VarianceBudget(
            var_obs=jnp.array([0.01, 0.04]),
            var_sim=jnp.array([0.0, 0.0]),
            var_disc=jnp.array([0.0, 0.0]),
        )
        imp = implausibility(m_sim, m_obs, budget)
        # First row: diff=0 -> I=0
        assert float(imp[0]) == pytest.approx(0.0)
        # Second row: moment 0 has |0.1|/sqrt(0.01) = 1; moment 1 has |0.1|/sqrt(0.04) = 0.5
        assert float(imp[1]) == pytest.approx(1.0, rel=1e-4)

    def test_nroy_retention(self) -> None:
        imp = jnp.array([0.5, 2.5, 3.5, 1.0])
        mask = retain_nroy(imp, threshold=3.0)
        np.testing.assert_array_equal(np.asarray(mask), np.array([True, True, False, True]))

    def test_rbf_gp_predicts_training_points(self) -> None:
        rng = np.random.default_rng(10)
        X = rng.normal(size=(20, 3))
        y = np.sin(X[:, 0]) + 0.5 * X[:, 1]
        gp = fit_rbf_gp(jnp.asarray(X), jnp.asarray(y), noise_var=1e-6)
        mean, var = gp.predict(jnp.asarray(X))
        # Low noise -> near-exact interpolation at training points
        np.testing.assert_allclose(mean, y, atol=5e-2)
        assert bool(jnp.all(var >= 0))

    def test_hm_waves_end_to_end(self) -> None:
        # Two-wave integration test per advisor: end-to-end HM on a toy
        # quadratic sim. No kernel needed — this exercises the wave plumbing.
        D = 3
        theta_star = jnp.array([0.5, -0.2, 1.0])

        def sim_toy(theta: jnp.ndarray) -> jnp.ndarray:
            return jnp.concatenate([theta, theta * theta])

        m_obs = sim_toy(theta_star)
        budget = VarianceBudget(
            var_obs=jnp.full((m_obs.shape[0],), 0.01),
            var_sim=jnp.zeros_like(m_obs),
            var_disc=jnp.full((m_obs.shape[0],), 0.01),
        )

        def prior_sampler(key: jax.Array, n: int) -> jnp.ndarray:
            return jax.random.uniform(key, (n, D), minval=-2.0, maxval=2.0)

        results = run_hm_waves(
            sim_toy, m_obs, budget, prior_sampler,
            key=jax.random.key(0),
            config=HMWaveConfig(n_candidates_per_wave=200, max_waves=2),
        )
        assert len(results) >= 1
        # NROY retention should tighten when the true theta is inside the box.
        wave1 = results[0]
        assert wave1.n_out > 0
        assert wave1.retention_rate < 1.0


# ---------------------------------------------------------------------------
# T3.31: SBC + TARP
# ---------------------------------------------------------------------------


class TestSBCandTARP:
    def test_sbc_produces_sensible_output(self) -> None:
        # Interface test: SBC runs end-to-end on a toy posterior and returns
        # arrays of the right shape with finite values. A truly Bayesian-
        # calibrated fake would require a conjugate model; we test the
        # miscalibrated case below to get the informative signal.
        N, D, S = 50, 3, 100
        key1, key2 = jax.random.split(jax.random.key(0))
        theta = jax.random.normal(key1, (N, D))
        samples = fake_well_calibrated_posterior(theta, sigma=1.0, n_samples=S, key=key2)
        rep = sbc_uniformity(theta, samples)
        assert rep.ranks.shape == (N, D)
        assert rep.ks_statistic.shape == (D,)
        assert bool(jnp.all(jnp.isfinite(rep.ks_statistic)))

    def test_sbc_narrow_posterior_fails_ks(self) -> None:
        # Miscalibrated: posterior too narrow
        N, D, S = 80, 2, 200
        key1, key2 = jax.random.split(jax.random.key(1))
        theta = jax.random.normal(key1, (N, D))
        # Bad: all samples at the truth (zero variance) — ranks pile at 0
        samples = jnp.broadcast_to(theta[:, None, :], (N, S, D))
        rep = sbc_uniformity(theta, samples)
        # KS should be very high
        assert float(rep.ks_statistic.max()) > 0.3

    def test_tarp_produces_sensible_output(self) -> None:
        # Interface test: TARP runs end-to-end, produces coverage curve of
        # the right shape with values in [0, 1]. Passing "calibrated"
        # verification requires real Bayesian samples from T3.26; here we
        # just de-risk the plumbing.
        N, D, S = 100, 3, 80
        key1, key2, key3 = jax.random.split(jax.random.key(2), 3)
        theta = jax.random.normal(key1, (N, D))
        samples = fake_well_calibrated_posterior(theta, sigma=1.0, n_samples=S, key=key2)
        ref = jax.random.normal(key3, (N, D))
        rep = tarp_coverage(theta, samples, reference_draws=ref, tolerance=0.1)
        assert rep.coverage.shape == rep.alphas.shape
        assert bool(jnp.all(rep.coverage >= 0.0))
        assert bool(jnp.all(rep.coverage <= 1.0))
        assert 0.0 <= rep.max_deviation <= 1.0
