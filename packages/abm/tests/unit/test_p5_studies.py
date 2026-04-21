"""P5 tests: KPI, LHS, Sobol/Morris, UQ fan chart, power analysis, manifest,
best-mean optimisation."""

from __future__ import annotations

import json
from pathlib import Path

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
from abm.studies import (
    KPIFn,
    LHSResult,
    StudyManifest,
    average_awareness,
    brand_sales,
    final_period_share,
    latin_hypercube,
    lhs_coverage_metric,
    morris_elementary_effects,
    power_curve,
    sobol_indices,
    total_sales,
    uq_fan_chart,
    write_study_manifest,
    z_test_of_means,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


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


def _inputs(cfg: KernelConfig, spend: float = 1.0) -> KernelInputs:
    T, B, R, K, N, M = cfg.horizon, cfg.n_brands, cfg.n_regions, cfg.n_channels, cfg.n_agents, cfg.n_macro
    return KernelInputs(
        media_spend=jnp.full((T, B, R, K), spend),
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
# KPI
# ---------------------------------------------------------------------------


class TestKPI:
    def test_total_sales_is_sum(self) -> None:
        cfg = _cfg()
        out = run_kernel(cfg, _inputs(cfg), _params(cfg), jax.random.key(0))
        kpi = total_sales()
        np.testing.assert_allclose(float(kpi(out)), float(out.brand_sales.sum()), rtol=1e-6)

    def test_brand_sales_matches_slice(self) -> None:
        cfg = _cfg()
        out = run_kernel(cfg, _inputs(cfg), _params(cfg), jax.random.key(0))
        for b in range(cfg.n_brands):
            kpi = brand_sales(b)
            np.testing.assert_allclose(
                float(kpi(out)), float(out.brand_sales[:, b, 0].sum()), rtol=1e-6
            )

    def test_final_period_share_picks_last_t(self) -> None:
        cfg = _cfg()
        out = run_kernel(cfg, _inputs(cfg), _params(cfg), jax.random.key(0))
        kpi = final_period_share(brand=0)
        np.testing.assert_allclose(
            float(kpi(out)), float(out.share[-1, 0, 0]), rtol=1e-6
        )

    def test_average_awareness_mean_over_t(self) -> None:
        cfg = _cfg()
        out = run_kernel(cfg, _inputs(cfg), _params(cfg), jax.random.key(0))
        kpi = average_awareness(brand=0)
        np.testing.assert_allclose(
            float(kpi(out)), float(out.awareness_segment[:, 0, 0].mean()), rtol=1e-6
        )


# ---------------------------------------------------------------------------
# T5.3 LHS
# ---------------------------------------------------------------------------


class TestLHS:
    def test_shape_and_bounds(self) -> None:
        res = latin_hypercube(
            n=50, low=np.array([0.0, -1.0, 2.0]), high=np.array([1.0, 1.0, 5.0]),
            seed=0, optimisation=None,
        )
        assert res.samples.shape == (50, 3)
        assert (res.samples >= res.low).all()
        assert (res.samples <= res.high).all()

    def test_discrepancy_finite(self) -> None:
        res = latin_hypercube(
            n=30, low=np.zeros(2), high=np.ones(2), seed=0, optimisation=None
        )
        assert np.isfinite(res.discrepancy)

    def test_coverage_metric_is_positive(self) -> None:
        res = latin_hypercube(
            n=40, low=np.zeros(3), high=np.ones(3), seed=1, optimisation=None
        )
        assert lhs_coverage_metric(res.samples) > 0


# ---------------------------------------------------------------------------
# T5.2 Sobol + Morris
# ---------------------------------------------------------------------------


class TestSensitivity:
    def test_sobol_identifies_dominant_parameter(self) -> None:
        # y = 10 * x0 + 0.01 * x1 -> S_i[0] should dominate
        def sim(x: np.ndarray) -> float:
            return 10.0 * x[0] + 0.01 * x[1]

        res = sobol_indices(
            sim, low=np.zeros(2), high=np.ones(2),
            parameter_names=("alpha", "beta"),
            n_base=256, seed=0,
        )
        assert res.first_order.shape == (2,)
        # x0 carries essentially all of the variance
        assert res.first_order[0] > 0.95
        assert res.first_order[1] < 0.05

    def test_morris_flags_insensitive_parameter(self) -> None:
        def sim(x: np.ndarray) -> float:
            return 5.0 * x[0] + 0.0 * x[1] + 0.1 * x[2]

        res = morris_elementary_effects(
            sim, low=np.zeros(3), high=np.ones(3),
            n_trajectories=20, seed=0,
        )
        # x1 should have near-zero mu_star
        assert res.mu_star.shape == (3,)
        assert res.mu_star[0] > res.mu_star[1]
        assert res.mu_star[2] >= res.mu_star[1]


# ---------------------------------------------------------------------------
# T5.4 UQ fan chart
# ---------------------------------------------------------------------------


class TestUQFanChart:
    def test_percentile_shapes(self) -> None:
        from abm.calibration.smm import ParamSpace

        cfg = _cfg()
        inputs = _inputs(cfg)
        p = _params(cfg)
        space = ParamSpace.from_template(p)
        rng = np.random.default_rng(0)
        posterior = np.asarray(space.to_unconstrained(p))[None, :] + 0.05 * rng.standard_normal((15, space.dim))

        def sim_fn(pp: Params):
            return run_kernel(cfg, inputs, pp, jax.random.key(0))

        kpis = {
            "total_sales_per_t": lambda out: out.brand_sales.sum(axis=(1, 2)),
            "share_b0": lambda out: out.share[:, 0, 0],
        }
        fc = uq_fan_chart(
            posterior, sim_fn, space, kpis,
            percentiles=(5, 50, 95),
            max_posterior_samples=10,
        )
        assert fc.kpi_names == ("total_sales_per_t", "share_b0")
        for name in fc.kpi_names:
            assert fc.posterior_bands[name].shape == (3, cfg.horizon)

    def test_nroy_bands_populate_when_supplied(self) -> None:
        from abm.calibration.smm import ParamSpace

        cfg = _cfg()
        inputs = _inputs(cfg)
        p = _params(cfg)
        space = ParamSpace.from_template(p)
        rng = np.random.default_rng(1)
        posterior = np.asarray(space.to_unconstrained(p))[None, :] + 0.02 * rng.standard_normal((10, space.dim))
        nroy = np.asarray(space.to_unconstrained(p))[None, :] + 0.1 * rng.standard_normal((8, space.dim))

        def sim_fn(pp: Params):
            return run_kernel(cfg, inputs, pp, jax.random.key(0))

        kpis = {"sales": lambda out: out.brand_sales.sum(axis=(1, 2))}
        fc = uq_fan_chart(
            posterior, sim_fn, space, kpis,
            nroy_samples_flat=nroy, max_posterior_samples=8, max_nroy_samples=6,
        )
        assert fc.nroy_min is not None
        assert fc.nroy_max is not None
        assert fc.nroy_min["sales"].shape == (cfg.horizon,)


# ---------------------------------------------------------------------------
# T5.6 Power analysis
# ---------------------------------------------------------------------------


class TestPowerCurve:
    def test_power_increases_with_n(self) -> None:
        def sim_h0(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
            rng = np.random.default_rng(seed)
            return rng.standard_normal(n), rng.standard_normal(n)

        def sim_h1(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
            rng = np.random.default_rng(seed)
            return rng.standard_normal(n) + 0.5, rng.standard_normal(n)

        test = z_test_of_means(alpha=0.05, sigma=1.0)
        curve = power_curve(
            sim_h0, sim_h1, test,
            sample_sizes=(20, 80, 200),
            n_replicates=80, effect_size=0.5,
        )
        # Power should increase monotonically with n
        assert curve.power[0] < curve.power[-1]
        # Power at largest n should be high
        assert curve.power[-1] > 0.8

    def test_type_I_error_near_alpha(self) -> None:
        def sim(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
            rng = np.random.default_rng(seed)
            return rng.standard_normal(n), rng.standard_normal(n)

        test = z_test_of_means(alpha=0.05, sigma=1.0)
        curve = power_curve(
            sim, sim, test,
            sample_sizes=(60,), n_replicates=200,
        )
        # Type-I error should be near alpha=0.05 (MC noise gives ~+/-0.04)
        assert 0.0 <= curve.type_i_error[0] <= 0.15


# ---------------------------------------------------------------------------
# T5.11 Manifest writer
# ---------------------------------------------------------------------------


class TestStudyManifest:
    def test_roundtrip_json(self, tmp_path: Path) -> None:
        m = StudyManifest(
            study_type="sobol",
            study_config={"n_base": 256, "seed": 0},
            code_version="abc123",
            dataset_fp="ds-fp",
            config_fp="cf-fp",
            seed_sequence=[0, 1, 2],
            artifacts={"indices": "studies/s1/indices.parquet"},
            worker_image_digest="sha256:def",
        )
        p = tmp_path / "manifest.json"
        write_study_manifest(m, p)
        with p.open() as f:
            payload = json.load(f)
        assert payload["study_type"] == "sobol"
        assert payload["code_version"] == "abc123"
        assert payload["seed_sequence"] == [0, 1, 2]
        assert payload["artifacts"]["indices"].endswith(".parquet")


# ---------------------------------------------------------------------------
# T5.9a best-mean optimisation
# ---------------------------------------------------------------------------


class TestBestMeanOptim:
    def test_optimum_allocates_to_higher_response_channel(self) -> None:
        from abm.optimization import BestMeanConfig, optimise_best_mean

        # Synthetic KPI: alloc[0] returns 2x what alloc[1] returns.
        # Ignores posterior theta (no sensitivity) -- verifies the
        # allocation loop.
        def kpi_fn(alloc, params):  # type: ignore[no-untyped-def]
            return 2.0 * alloc[0] + 1.0 * alloc[1]

        # Fake posterior in D=3 unconstrained space; doesn't matter for kpi
        posterior = np.zeros((10, 3))

        cfg = _cfg()
        from abm.calibration.smm import ParamSpace
        space = ParamSpace.from_template(_params(cfg))
        # Pad posterior to match space.dim
        posterior = np.zeros((10, space.dim))

        result = optimise_best_mean(
            kpi_fn, posterior, space,
            n_alloc=2, total_budget=10.0,
            config=BestMeanConfig(max_iter=200, lr=0.1, n_posterior_samples=5),
        )
        assert result.allocation.shape == (2,)
        np.testing.assert_allclose(float(result.allocation.sum()), 10.0, rtol=1e-4)
        # First channel should get the larger share
        assert result.allocation[0] > result.allocation[1]

    def test_allocation_remains_in_budget(self) -> None:
        from abm.optimization import BestMeanConfig, optimise_best_mean

        def kpi_fn(alloc, params):  # type: ignore[no-untyped-def]
            return jnp.sqrt(alloc[0]) + jnp.sqrt(alloc[1]) + jnp.sqrt(alloc[2])

        cfg = _cfg()
        from abm.calibration.smm import ParamSpace
        space = ParamSpace.from_template(_params(cfg))
        posterior = np.zeros((10, space.dim))
        result = optimise_best_mean(
            kpi_fn, posterior, space,
            n_alloc=3, total_budget=5.0,
            config=BestMeanConfig(max_iter=80, lr=0.05, n_posterior_samples=5),
        )
        np.testing.assert_allclose(float(result.allocation.sum()), 5.0, rtol=1e-4)
        assert bool((result.allocation >= 0).all())
