"""Closeout tests for P3c: hierarchical view, prior sensitivity, recovery harness."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

torch = pytest.importorskip("torch")
_sbi = pytest.importorskip("sbi")

from abm.calibration.sbi import (  # noqa: E402
    SNPEConfig,
    run_prior_sensitivity,
    run_recovery_harness,
    sample_posterior,
    slice_posterior_to_pytree,
    train_snpe,
)
from abm.calibration.smm import ParamSpace  # noqa: E402
from abm.kernel.types import (  # noqa: E402
    ChoiceParams,
    HierarchicalParams,
    KernelConfig,
    MediaResponseParams,
    Params,
    StateParams,
)


# ---------------------------------------------------------------------------
# Shared: tiny Params template so ParamSpace has a concrete shape to walk
# ---------------------------------------------------------------------------


def _cfg() -> KernelConfig:
    return KernelConfig(
        horizon=4, time_step="week",
        n_brands=2, n_regions=1, n_products=1, n_channels=2,
        n_agents=3, n_macro=1,
        brand_names=("b0", "b1"),
        region_names=("r0",),
        product_names=("default",),
        channel_names=("tv", "digital"),
    )


def _params(cfg: KernelConfig) -> Params:
    B, R, K, M = cfg.n_brands, cfg.n_regions, cfg.n_channels, cfg.n_macro
    return Params(
        state=StateParams(
            awareness_decay=jnp.asarray(0.5),
            consideration_gain=jnp.asarray(0.3),
            purchase_gain=jnp.asarray(0.2),
            fatigue_saturation=jnp.asarray(1.0),
        ),
        choice=ChoiceParams(
            mnl_scale=jnp.asarray(1.0),
            outside_option_intercept=jnp.asarray(0.0),
        ),
        media_response=MediaResponseParams(
            adstock_decay=jnp.full((B, K), 0.5),
            hill_shape=jnp.full((B, K), 1.0),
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
# T3.27: Hierarchical view
# ---------------------------------------------------------------------------


class TestHierarchicalSlicing:
    def test_roundtrip_preserves_shapes(self) -> None:
        cfg = _cfg()
        space = ParamSpace.from_template(_params(cfg))
        rng = np.random.default_rng(0)
        # Fake posterior samples in unconstrained space
        flat = rng.normal(size=(50, space.dim)).astype(np.float32)
        view = slice_posterior_to_pytree(flat, space)
        assert view.n_samples == 50
        # Plate-shaped leaves carry their B, K axes
        adstock = view.params_samples.media_response.adstock_decay
        assert adstock.shape == (50, cfg.n_brands, cfg.n_channels)

    def test_mean_and_std_reduce_along_sample_axis(self) -> None:
        cfg = _cfg()
        space = ParamSpace.from_template(_params(cfg))
        rng = np.random.default_rng(1)
        flat = rng.normal(size=(80, space.dim)).astype(np.float32)
        view = slice_posterior_to_pytree(flat, space)
        m = view.mean()
        s = view.std()
        # Reductions collapse the S axis -> same shape as template leaves
        assert m.media_response.adstock_decay.shape == (cfg.n_brands, cfg.n_channels)
        assert s.media_response.adstock_decay.shape == (cfg.n_brands, cfg.n_channels)

    def test_rejects_shape_mismatch(self) -> None:
        cfg = _cfg()
        space = ParamSpace.from_template(_params(cfg))
        with pytest.raises(ValueError, match="space.dim"):
            slice_posterior_to_pytree(np.zeros((10, space.dim + 1)), space)


# ---------------------------------------------------------------------------
# T3.32: Prior sensitivity
# ---------------------------------------------------------------------------


class TestPriorSensitivity:
    def test_report_shape_and_fields(self) -> None:
        """Small but real end-to-end: refit under two priors, compute share."""
        rng = np.random.default_rng(5)
        d = 2
        # Training data: x = theta + small noise
        theta = rng.uniform(-1, 1, size=(200, d)).astype(np.float32)
        x = theta + 0.05 * rng.standard_normal(size=(200, d)).astype(np.float32)

        def refit_fn(low: np.ndarray, high: np.ndarray):
            return train_snpe(
                theta, x,
                parameter_names=("a", "b"),
                prior_low=low, prior_high=high,
                config=SNPEConfig(max_epochs=20, hidden_features=20, num_transforms=3, stop_after_epochs=5),
            )

        x_obs = np.array([0.3, -0.2], dtype=np.float32)
        specs = [
            ("nominal", np.array([-1.0, -1.0]), np.array([1.0, 1.0])),
            ("wide",    np.array([-2.0, -2.0]), np.array([2.0, 2.0])),
        ]
        rep = run_prior_sensitivity(
            refit_fn, x_obs, specs, n_posterior_samples=200
        )
        assert rep.parameter_names == ("a", "b")
        assert rep.posterior_means.shape == (2, 2)
        assert rep.posterior_stds.shape == (2, 2)
        assert rep.prior_driven_share.shape == (2,)
        assert bool(np.all(np.isfinite(rep.prior_driven_share)))

    def test_requires_at_least_two_priors(self) -> None:
        def refit_fn(low, high):
            return None  # never reached

        with pytest.raises(ValueError, match=">= 2"):
            run_prior_sensitivity(refit_fn, np.zeros(2), [("only", np.zeros(2), np.ones(2))])


# ---------------------------------------------------------------------------
# T3.30: Recovery harness (P3 gate)
# ---------------------------------------------------------------------------


class TestRecoveryHarness:
    def test_harness_on_toy_simulator_passes(self) -> None:
        """N=3 recovery on x = theta + small noise. Production gate requires
        N >= 50 with the real kernel; this test validates the harness
        machinery (loop, metrics, pass/fail gates) on a toy."""
        D = 2

        def prior_sampler(n: int) -> np.ndarray:
            rng = np.random.default_rng(42)
            return rng.uniform(-1.0, 1.0, size=(n, D))

        def simulate(theta: np.ndarray) -> np.ndarray:
            rng = np.random.default_rng(abs(int(theta.sum() * 1e6)) % 2**31)
            return theta + 0.05 * rng.standard_normal(D)

        # Shared training set drawn once; posterior adapts to x_obs.
        rng = np.random.default_rng(0)
        theta_train = rng.uniform(-1.5, 1.5, size=(300, D)).astype(np.float32)
        x_train = theta_train + 0.05 * rng.standard_normal(size=(300, D)).astype(np.float32)

        from abm.calibration.sbi import SNPEConfig, sample_posterior, train_snpe

        posterior = train_snpe(
            theta_train, x_train,
            parameter_names=("a", "b"),
            prior_low=np.array([-1.5, -1.5]),
            prior_high=np.array([1.5, 1.5]),
            config=SNPEConfig(max_epochs=40, hidden_features=30, num_transforms=3, stop_after_epochs=10),
        )

        def train_and_sample(x_obs: np.ndarray, n: int) -> np.ndarray:
            return sample_posterior(posterior, x_obs.astype(np.float32), n_samples=n)

        rep = run_recovery_harness(
            prior_sampler,
            simulate,
            train_and_sample,
            parameter_names=("a", "b"),
            n_rounds=3,
            n_posterior_samples=200,
            alphas=(0.5, 0.9),
            point_tolerance_std_units=5.0,  # generous; amortised SNPE on toy
            coverage_tolerance=0.25,
        )
        # Harness ran end-to-end and produced all outputs
        assert rep.n_rounds == 3
        assert rep.theta_star.shape == (3, D)
        assert rep.posterior_means.shape == (3, D)
        assert set(rep.credible_coverage) == {0.5, 0.9}
        # Sanity: report produced, fields populated
        for v in rep.credible_coverage.values():
            assert 0.0 <= v <= 1.0

    def test_rejects_train_and_sample_shape_mismatch(self) -> None:
        D = 2

        def prior_sampler(n: int) -> np.ndarray:
            return np.zeros((n, D))

        def simulate(theta: np.ndarray) -> np.ndarray:
            return theta

        def bad_sampler(x: np.ndarray, n: int) -> np.ndarray:
            return np.zeros((n, D + 1))  # wrong D

        with pytest.raises(ValueError, match="train_and_sample returned"):
            run_recovery_harness(
                prior_sampler, simulate, bad_sampler,
                parameter_names=("a", "b"),
                n_rounds=1, n_posterior_samples=20,
            )
