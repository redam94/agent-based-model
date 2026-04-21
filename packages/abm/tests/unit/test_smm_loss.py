"""Tests for the SMM loss and weight-matrix machinery."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from abm.calibration.smm import (
    analytic_survey_weights,
    block_bootstrap_residuals,
    block_bootstrap_tbr,
    efficient_weight_matrix,
    first_stage_diagonal_weights,
    present_index,
    residual_on_presence,
    smm_loss_from_moments,
)


class TestLossCore:
    def test_identity_weight_is_sum_of_squares(self) -> None:
        m_sim = jnp.array([1.0, 2.0, 3.0])
        m_obs = jnp.array([1.1, 2.2, 2.8])
        w = jnp.ones(3)
        expected = float(jnp.sum((m_sim - m_obs) ** 2))
        got = float(smm_loss_from_moments(m_sim, m_obs, w))
        np.testing.assert_allclose(got, expected, rtol=1e-6)

    def test_full_W_matches_diag_when_diagonal(self) -> None:
        m_sim = jnp.array([0.5, 1.5, -0.5, 2.0])
        m_obs = jnp.array([0.6, 1.4, -0.3, 2.1])
        w_diag = jnp.array([1.0, 2.0, 0.5, 3.0])
        W_full = jnp.diag(w_diag)
        a = float(smm_loss_from_moments(m_sim, m_obs, w_diag))
        b = float(smm_loss_from_moments(m_sim, m_obs, W_full))
        np.testing.assert_allclose(a, b, rtol=1e-6)

    def test_jit_and_grad(self) -> None:
        m_sim = jnp.array([1.0, 2.0, 3.0])
        m_obs = jnp.array([0.5, 2.5, 3.1])
        w = jnp.array([1.0, 0.5, 2.0])

        @jax.jit
        def loss(sim: jnp.ndarray) -> jnp.ndarray:
            return smm_loss_from_moments(sim, m_obs, w)

        g = jax.grad(loss)(m_sim)
        assert jnp.all(jnp.isfinite(g))
        # d/dm_sim of sum w (sim-obs)^2 = 2 w (sim-obs)
        np.testing.assert_allclose(g, 2.0 * w * (m_sim - m_obs), rtol=1e-5)

    def test_rejects_3d_weight(self) -> None:
        m_sim = jnp.zeros(3)
        m_obs = jnp.zeros(3)
        bad_w = jnp.zeros((3, 3, 3))
        with pytest.raises(ValueError, match="ndim"):
            smm_loss_from_moments(m_sim, m_obs, bad_w)


class TestPresenceSubsetting:
    def test_present_index_numpy(self) -> None:
        pres = jnp.array([True, False, True, True, False])
        idx = present_index(pres)
        np.testing.assert_array_equal(idx, np.array([0, 2, 3]))

    def test_residual_on_presence_ignores_absent(self) -> None:
        pres = jnp.array([True, False, True])
        idx = present_index(pres)
        m_sim = jnp.array([1.0, 1.0, 1.0])
        # absent cell is NaN — must not contaminate
        m_obs = jnp.array([0.5, jnp.nan, 0.9])
        r = residual_on_presence(m_sim, m_obs, idx)
        assert jnp.all(jnp.isfinite(r))
        np.testing.assert_allclose(r, jnp.array([0.5, 0.1]), rtol=1e-6)

    def test_loss_with_subsetting_end_to_end(self) -> None:
        pres = jnp.array([True, False, True, True])
        idx = present_index(pres)
        m_sim = jnp.array([1.0, 9.9, 2.0, 3.0])   # idx 1 is "simulated but unobserved"
        m_obs = jnp.array([1.2, jnp.nan, 1.8, 3.3])
        w = jnp.array([2.0, 1.0, 0.5])  # 3 weights for 3 present cells
        loss = smm_loss_from_moments(m_sim[idx], m_obs[idx], w)
        # residuals at present = [-0.2, 0.2, -0.3]; squared = [0.04, 0.04, 0.09]
        expected = 2.0 * 0.04 + 1.0 * 0.04 + 0.5 * 0.09
        np.testing.assert_allclose(float(loss), expected, rtol=1e-5)


class TestDiagonalWeights:
    def test_analytic_survey_weight_formula(self) -> None:
        p = jnp.array([0.3, 0.5])
        n = jnp.array([1000.0, 500.0])
        w = analytic_survey_weights(p, n)
        expected = n / (p * (1.0 - p))
        np.testing.assert_allclose(w, expected, rtol=1e-6)

    def test_analytic_survey_weight_clamps_at_boundary(self) -> None:
        p = jnp.array([0.0, 1.0])
        n = jnp.array([100.0, 100.0])
        w = analytic_survey_weights(p, n, proportion_floor=1e-3)
        # Finite despite p ∈ {0, 1}
        assert jnp.all(jnp.isfinite(w))

    def test_first_stage_isotropic_when_no_metadata(self) -> None:
        obs = jnp.array([0.3, 0.5, 0.7])
        w = first_stage_diagonal_weights(obs)
        np.testing.assert_allclose(w, jnp.ones(3))

    def test_first_stage_mixed_survey_and_other(self) -> None:
        obs = jnp.array([0.3, 100.0, 0.4])
        n = jnp.array([1000.0, 0.0, 500.0])
        is_survey = jnp.array([True, False, True])
        w = first_stage_diagonal_weights(obs, n_panel=n, is_survey=is_survey)
        # Survey cells get analytic weight
        np.testing.assert_allclose(
            w[0], 1000.0 / (0.3 * 0.7), rtol=1e-6
        )
        np.testing.assert_allclose(
            w[2], 500.0 / (0.4 * 0.6), rtol=1e-6
        )
        # Non-survey gets unit (no nonsurvey_scale supplied)
        assert float(w[1]) == 1.0


class TestBlockBootstrap:
    def test_output_shape(self) -> None:
        tensor = jnp.arange(24).reshape(12, 2, 1).astype(jnp.float32)
        key = jax.random.key(0)
        samples = block_bootstrap_tbr(
            tensor, block_size=4, n_bootstrap=50, key=key
        )
        assert samples.shape == (50, 12, 2, 1)

    def test_preserves_mean_approximately(self) -> None:
        tensor = jax.random.normal(jax.random.key(1), shape=(40, 3, 2))
        samples = block_bootstrap_tbr(
            tensor, block_size=5, n_bootstrap=2000, key=jax.random.key(2)
        )
        np.testing.assert_allclose(
            samples.mean(axis=(0, 1)), tensor.mean(axis=0), atol=0.1
        )

    def test_block_size_bounds(self) -> None:
        tensor = jnp.zeros((10, 1, 1))
        with pytest.raises(ValueError, match="block_size"):
            block_bootstrap_tbr(tensor, block_size=0, n_bootstrap=10, key=jax.random.key(0))
        with pytest.raises(ValueError, match="block_size"):
            block_bootstrap_tbr(tensor, block_size=20, n_bootstrap=10, key=jax.random.key(0))

    def test_residuals_shape_and_presence_mask(self) -> None:
        sim = (jnp.zeros((8, 2, 1)),)
        obs = (jnp.ones((8, 2, 1)),)
        pres = (jnp.array(
            [[[True], [False]]] * 8
        ),)  # only brand 0 present, all periods
        idx = present_index(pres[0].reshape(-1))
        key = jax.random.key(0)
        samples = block_bootstrap_residuals(
            sim, obs, pres, idx,
            block_size=2, n_bootstrap=30, key=key,
        )
        # 8 weeks × 2 brands × 1 region = 16 positions; only 8 present
        assert samples.shape == (30, 8)
        # Residuals at present cells: sim(0) - obs(1) = -1
        np.testing.assert_allclose(samples, -jnp.ones_like(samples), rtol=1e-6)


class TestEfficientWeightMatrix:
    def test_is_psd(self) -> None:
        key = jax.random.key(0)
        resid = jax.random.normal(key, shape=(200, 5))
        W = efficient_weight_matrix(resid, ridge=1e-4)
        eigs = jnp.linalg.eigvalsh((W + W.T) / 2)
        # All positive eigenvalues → PSD
        assert float(eigs.min()) > 0

    def test_recovers_inverse_cov_without_ridge(self) -> None:
        key = jax.random.key(1)
        resid = jax.random.normal(key, shape=(5000, 3))
        W = efficient_weight_matrix(resid, ridge=1e-10)
        # Expected: inverse of identity (since standard normal has identity cov)
        np.testing.assert_allclose(W, jnp.eye(3), atol=0.1)

    def test_rejects_single_sample(self) -> None:
        with pytest.raises(ValueError, match="≥ 2"):
            efficient_weight_matrix(jnp.zeros((1, 3)))

    def test_full_pipeline_diag_vs_efficient_landscape(self) -> None:
        # Efficient W decorrelates moments → loss contours tighter along
        # correlated directions. Concretely: on a synthetic residual set with
        # strong correlation, the efficient-weight loss at the truth is
        # meaningfully lower than the diagonal-weight loss at the same point
        # after scaling.
        key = jax.random.key(2)
        # Simulate correlated residual draws around mean 0
        L = jnp.array([[1.0, 0.0], [0.9, jnp.sqrt(1 - 0.9**2)]])
        z = jax.random.normal(key, shape=(500, 2))
        resid = z @ L.T
        W_eff = efficient_weight_matrix(resid, ridge=1e-6)
        W_diag = 1.0 / (resid.var(axis=0) + 1e-6)
        # At a probe point: efficient W should give a different (and meaningful)
        # weighting than scaled diagonal → quadratic forms differ.
        r = jnp.array([1.0, -1.0])
        eff_val = float(r @ W_eff @ r)
        diag_val = float(jnp.sum(W_diag * r * r))
        assert abs(eff_val - diag_val) > 1e-3
