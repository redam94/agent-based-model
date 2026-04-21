"""Tests for P4 validation ladder: report shape, holdout, PPC, coverage,
placebo, invariance, dose-response, support-distance, natural-experiment,
publish gate."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from abm.calibration.smm import ParamSpace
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
from abm.validation import (
    GateResult,
    ValidationReport,
    brand_holdout,
    classify_support_distance,
    dose_response_check,
    geo_holdout,
    invariance_check,
    natural_experiment_report,
    placebo_check,
    posterior_coverage_report,
    posterior_predictive_check,
    publish_gate,
    support_distance_report,
    time_holdout,
    write_gate_result,
    write_report_json,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _cfg(T: int = 8, B: int = 2, R: int = 2, K: int = 2, N: int = 3, M: int = 1) -> KernelConfig:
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
# ValidationReport shape
# ---------------------------------------------------------------------------


class TestValidationReport:
    def test_to_json_dict_coerces_types(self) -> None:
        r = ValidationReport(
            check_name="toy",
            passed=True,
            summary="ok",
            metrics={"a": 1.5, "b": float("nan"), "c": "text", "d": None, "e": np.float32(2.0)},
        )
        payload = r.to_json_dict()
        assert payload["passed"] is True
        assert payload["metrics"]["a"] == 1.5
        assert payload["metrics"]["b"] is None  # NaN coerced
        assert payload["metrics"]["c"] == "text"
        assert payload["metrics"]["d"] is None
        assert payload["metrics"]["e"] == 2.0

    def test_write_report_json(self, tmp_path: Path) -> None:
        r = ValidationReport(check_name="x", passed=False, summary="s", metrics={"a": 1.0})
        write_report_json(r, tmp_path / "sub" / "x.json")
        with (tmp_path / "sub" / "x.json").open() as f:
            data = json.load(f)
        assert data["check_name"] == "x"
        assert data["passed"] is False


# ---------------------------------------------------------------------------
# Holdout splitters (T4.5)
# ---------------------------------------------------------------------------


class TestHoldoutSplitters:
    def test_time_holdout_mask(self) -> None:
        cfg = _cfg(T=10)
        split = time_holdout(cfg, n_holdout_periods=3)
        assert split.period_mask.sum() == 7
        assert not split.period_mask[-1]
        assert split.period_mask[0]
        assert split.region_mask.all()
        assert split.brand_mask.all()

    def test_time_holdout_rejects_full_holdout(self) -> None:
        cfg = _cfg(T=5)
        with pytest.raises(ValueError):
            time_holdout(cfg, n_holdout_periods=5)

    def test_geo_holdout_by_name(self) -> None:
        cfg = _cfg(R=3)
        split = geo_holdout(cfg, hold_out_regions=["r1"])
        assert int(split.region_mask.sum()) == 2
        assert not split.region_mask[1]

    def test_geo_holdout_rejects_unknown(self) -> None:
        cfg = _cfg(R=3)
        with pytest.raises(ValueError, match="unknown regions"):
            geo_holdout(cfg, hold_out_regions=["nowhere"])

    def test_brand_holdout_preserves_others(self) -> None:
        cfg = _cfg(B=3)
        split = brand_holdout(cfg, hold_out_brands=["b2"])
        assert int(split.brand_mask.sum()) == 2
        assert split.n_fit < cfg.horizon * cfg.n_brands * cfg.n_regions

    def test_cell_masks_complementary(self) -> None:
        cfg = _cfg()
        split = time_holdout(cfg, n_holdout_periods=2)
        fit = split.fit_cell_mask()
        held = split.holdout_cell_mask()
        assert fit.sum() + held.sum() == cfg.horizon * cfg.n_brands * cfg.n_regions
        assert not (fit & held).any()


# ---------------------------------------------------------------------------
# PPC (T4.6) + Coverage (T4.7) via posterior samples
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def kernel_bundle():
    cfg = _cfg()
    inputs = _inputs(cfg)
    params = _params(cfg)
    space = ParamSpace.from_template(params)
    key = jax.random.key(0)

    def sim_fn(p: Params):
        out = run_kernel(cfg, inputs, p, key)
        return project_kernel_output(out, cfg)

    m_obs = sim_fn(params)
    x_true = space.to_unconstrained(params)
    rng = np.random.default_rng(0)
    # Fake posterior samples: Gaussian around x_true
    posterior_samples = np.asarray(x_true)[None, :] + 0.1 * rng.standard_normal(
        size=(30, space.dim)
    )
    return {
        "cfg": cfg, "sim_fn": sim_fn, "m_obs": m_obs, "space": space,
        "posterior_samples": posterior_samples,
    }


class TestPPC:
    def test_ppc_passes_on_truth(self, kernel_bundle) -> None:
        rep = posterior_predictive_check(
            kernel_bundle["posterior_samples"],
            kernel_bundle["sim_fn"],
            kernel_bundle["space"],
            kernel_bundle["m_obs"],
            max_samples=20,
            fail_threshold=0.2,  # generous for a lightweight test
        )
        assert rep.check_name == "ppc"
        assert rep.passed
        assert "fraction_out" in rep.metrics
        assert rep.blocks is not None
        assert "brand_sales" in rep.blocks

    def test_ppc_fails_on_bad_observation(self, kernel_bundle) -> None:
        # Inflate observed moments so they fall outside the envelope
        from abm.observation.moments import Moments

        m = kernel_bundle["m_obs"]
        bad = Moments(
            values=m.values * 100.0,
            names=m.names,
            block_spec=m.block_spec,
        )
        rep = posterior_predictive_check(
            kernel_bundle["posterior_samples"],
            kernel_bundle["sim_fn"],
            kernel_bundle["space"],
            bad,
            max_samples=20,
        )
        assert not rep.passed


# ---------------------------------------------------------------------------
# Coverage (T4.7)
# ---------------------------------------------------------------------------


class TestCoverage:
    def test_coverage_report_structure(self, kernel_bundle) -> None:
        cfg = kernel_bundle["cfg"]
        split = time_holdout(cfg, n_holdout_periods=2)
        rep = posterior_coverage_report(
            kernel_bundle["posterior_samples"],
            kernel_bundle["sim_fn"],
            kernel_bundle["space"],
            kernel_bundle["m_obs"],
            split,
            alphas=(0.5, 0.9),
            max_samples=20,
            coverage_tolerance=0.5,  # loose for the fake posterior
        )
        assert rep.check_name == "coverage"
        assert "coverage_50" in rep.metrics
        assert "coverage_90" in rep.metrics
        # Coverage fractions are in [0, 1]
        for alpha_pct in (50, 90):
            v = rep.metrics[f"coverage_{alpha_pct}"]
            assert 0.0 <= float(v) <= 1.0  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Placebo (T4.8)
# ---------------------------------------------------------------------------


class TestPlacebo:
    def test_identical_moments_pass(self, kernel_bundle) -> None:
        m = kernel_bundle["m_obs"]
        rep = placebo_check(m, m)
        assert rep.passed
        assert rep.metrics["max_relative_delta"] == 0.0  # type: ignore[operator]

    def test_large_delta_fails(self, kernel_bundle) -> None:
        from abm.observation.moments import Moments

        m = kernel_bundle["m_obs"]
        moved = Moments(values=m.values * 2.0, names=m.names, block_spec=m.block_spec)
        rep = placebo_check(m, moved, tolerance=0.05)
        assert not rep.passed


# ---------------------------------------------------------------------------
# Dose-response (T4.10)
# ---------------------------------------------------------------------------


class TestDoseResponse:
    def test_monotone_kpi_passes(self) -> None:
        rep = dose_response_check(lambda f: 10.0 * f, factors=(0.8, 1.0, 1.2))
        assert rep.passed

    def test_non_monotone_flagged(self) -> None:
        # Inverted-U response
        rep = dose_response_check(
            lambda f: -((f - 1.0) ** 2), factors=(0.8, 1.0, 1.2)
        )
        assert not rep.passed
        assert int(rep.metrics["n_violations"]) > 0


# ---------------------------------------------------------------------------
# Invariance (T4.9)
# ---------------------------------------------------------------------------


class TestInvariance:
    def test_same_regime_passes(self) -> None:
        rng = np.random.default_rng(0)
        a = rng.standard_normal((100, 3))
        b = rng.standard_normal((100, 3))
        rep = invariance_check(a, b, ("p0", "p1", "p2"), sigma_threshold=3.0)
        assert rep.passed

    def test_drifted_regime_fails(self) -> None:
        rng = np.random.default_rng(1)
        a = rng.standard_normal((100, 2))
        b = rng.standard_normal((100, 2)) + np.array([5.0, 0.0])  # huge drift in p0
        rep = invariance_check(a, b, ("p0", "p1"), sigma_threshold=2.0)
        assert not rep.passed
        assert int(rep.metrics["n_violations"]) >= 1
        # per-param block reports drift
        per = rep.blocks["per_parameter"]
        assert per["p0"]["violates"] is True
        assert per["p1"]["violates"] is False


# ---------------------------------------------------------------------------
# Support distance (T4.11)
# ---------------------------------------------------------------------------


class TestSupportDistance:
    def test_inside_scenario_passes(self) -> None:
        rng = np.random.default_rng(0)
        X = rng.standard_normal(size=(200, 3))
        scenario = np.zeros(3)  # at training centre
        result = classify_support_distance(scenario, X)
        assert result.envelope_class == "inside"
        rep = support_distance_report(result)
        assert rep.passed

    def test_outside_scenario_requires_acknowledgement(self) -> None:
        rng = np.random.default_rng(1)
        X = rng.standard_normal(size=(200, 3))
        scenario = np.array([10.0, 10.0, 10.0])  # far outside
        result = classify_support_distance(scenario, X)
        assert result.envelope_class == "outside"
        rep = support_distance_report(result, acknowledged_extrapolation=False)
        assert not rep.passed
        rep_ack = support_distance_report(result, acknowledged_extrapolation=True)
        assert rep_ack.passed


# ---------------------------------------------------------------------------
# Natural-experiment backtest (T4.12)
# ---------------------------------------------------------------------------


class TestNaturalExperiment:
    def test_observed_inside_interval_passes(self) -> None:
        samples = np.random.default_rng(0).normal(loc=10.0, scale=1.0, size=500)
        rep = natural_experiment_report(10.1, samples, alpha=0.9)
        assert rep.passed
        assert rep.metrics["covered"] is True

    def test_observed_outside_interval_fails(self) -> None:
        samples = np.random.default_rng(1).normal(loc=10.0, scale=1.0, size=500)
        rep = natural_experiment_report(100.0, samples, alpha=0.9)
        assert not rep.passed


# ---------------------------------------------------------------------------
# Publish gate (T4.14)
# ---------------------------------------------------------------------------


def _mk_report(name: str, passed: bool) -> ValidationReport:
    return ValidationReport(check_name=name, passed=passed, summary=f"{name} ok")


class TestModelComparisonScaffolding:
    def test_rank_by_holdout_log_score(self) -> None:
        from abm.validation import VariantResult, rank_variants

        variants = [
            VariantResult(
                name="R1", holdout_log_score=-0.5,
                ppi_coverage_50=0.5, ppi_coverage_90=0.9,
                nroy_stability=0.8, synthetic_recovery_rate=0.9,
            ),
            VariantResult(
                name="default", holdout_log_score=-0.3,
                ppi_coverage_50=0.52, ppi_coverage_90=0.91,
                nroy_stability=0.85, synthetic_recovery_rate=0.92,
            ),
            VariantResult(
                name="R3", holdout_log_score=-0.8,
                ppi_coverage_50=0.48, ppi_coverage_90=0.88,
                nroy_stability=0.7, synthetic_recovery_rate=0.8,
            ),
        ]
        rep = rank_variants(variants)
        assert rep.winner == "default"
        assert [v.name for v in rep.variants] == ["default", "R1", "R3"]

    def test_tiebreaker_on_ppi_coverage_closeness(self) -> None:
        from abm.validation import VariantResult, rank_variants

        # Tied primary score; the one with coverage closer to 0.9 wins
        variants = [
            VariantResult(
                name="off_target", holdout_log_score=-0.5,
                ppi_coverage_50=0.5, ppi_coverage_90=0.7,
                nroy_stability=0.9, synthetic_recovery_rate=0.9,
            ),
            VariantResult(
                name="on_target", holdout_log_score=-0.5,
                ppi_coverage_50=0.5, ppi_coverage_90=0.91,
                nroy_stability=0.9, synthetic_recovery_rate=0.9,
            ),
        ]
        rep = rank_variants(variants)
        assert rep.winner == "on_target"


class TestPublishGate:
    def test_all_pass(self) -> None:
        g = publish_gate(
            ppc=_mk_report("ppc", True),
            recovery=_mk_report("recovery", True),
            invariance=_mk_report("invariance", True),
        )
        assert g.passed
        assert g.failing_checks == ()

    def test_one_fail_blocks(self) -> None:
        g = publish_gate(
            ppc=_mk_report("ppc", True),
            recovery=_mk_report("recovery", False),
            invariance=_mk_report("invariance", True),
        )
        assert not g.passed
        assert "recovery" in g.failing_checks

    def test_missing_required_report_blocks(self) -> None:
        g = publish_gate(
            ppc=_mk_report("ppc", True),
            recovery=None,
            invariance=_mk_report("invariance", True),
        )
        assert not g.passed
        assert any("recovery" in c for c in g.failing_checks)

    def test_sbc_not_required_by_default(self) -> None:
        g = publish_gate(
            ppc=_mk_report("ppc", True),
            recovery=_mk_report("recovery", True),
            invariance=_mk_report("invariance", True),
            sbc=None,
        )
        assert g.passed

    def test_sbc_required_and_missing_fails(self) -> None:
        g = publish_gate(
            ppc=_mk_report("ppc", True),
            recovery=_mk_report("recovery", True),
            invariance=_mk_report("invariance", True),
            sbc=None,
            require_sbc=True,
        )
        assert not g.passed

    def test_write_gate_result(self, tmp_path: Path) -> None:
        g = publish_gate(
            ppc=_mk_report("ppc", True),
            recovery=_mk_report("recovery", True),
            invariance=_mk_report("invariance", True),
        )
        write_gate_result(g, tmp_path)
        assert (tmp_path / "validation" / "gate.json").exists()
        assert (tmp_path / "validation" / "ppc.json").exists()
        with (tmp_path / "validation" / "gate.json").open() as f:
            data = json.load(f)
        assert data["passed"] is True
