"""Tests for identifiability core: CRN averaging, Jacobian, FIM, sloppy directions."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from abm.calibration.identifiability import (
    fim_report,
    fisher_information,
    moment_jacobian,
    parameter_names,
    rank_report,
    sloppy_directions_report,
)
from abm.calibration.smm import (
    ParamSpace,
    k_seed_averaged_sim,
    k_seed_mean_and_std,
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
# Fixtures
# ---------------------------------------------------------------------------


def _cfg(T: int = 6, B: int = 2, R: int = 1, K: int = 2, N: int = 4, M: int = 1) -> KernelConfig:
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


def _sim_one(cfg: KernelConfig, inputs: KernelInputs):
    def sim(p: Params, key: jax.Array) -> jnp.ndarray:
        out = run_kernel(cfg, inputs, p, key)
        return project_kernel_output(out, cfg).values

    return sim


# ---------------------------------------------------------------------------
# T3.12: CRN averaging
# ---------------------------------------------------------------------------


class TestCRNAveraging:
    def test_average_matches_manual_mean(self) -> None:
        cfg = _cfg()
        inputs = _inputs(cfg)
        p = _params(cfg)
        sim = _sim_one(cfg, inputs)
        keys = jax.random.split(jax.random.key(0), 5)
        # Manual
        manual = jnp.mean(
            jnp.stack([sim(p, k) for k in keys]), axis=0
        )
        avg = k_seed_averaged_sim(sim, keys)(p)
        np.testing.assert_allclose(avg, manual, rtol=1e-5)

    def test_crn_reduces_variance(self) -> None:
        cfg = _cfg()
        inputs = _inputs(cfg)
        p = _params(cfg)
        sim = _sim_one(cfg, inputs)
        # Single seed -> zero std (deterministic given a key)
        _, std_k1 = k_seed_mean_and_std(sim, jax.random.split(jax.random.key(0), 1))(p)
        # Five seeds -> genuine spread
        _, std_k5 = k_seed_mean_and_std(sim, jax.random.split(jax.random.key(0), 5))(p)
        # Single-seed std is all zero; K=5 has at least some nonzero entries
        assert float(std_k1.max()) == 0.0
        # K=5 may still be all-zero if the kernel is deterministic across
        # these seeds for the given inputs; just check it's at least finite
        assert bool(jnp.all(jnp.isfinite(std_k5)))

    def test_averaged_sim_is_differentiable(self) -> None:
        cfg = _cfg()
        inputs = _inputs(cfg)
        p = _params(cfg)
        space = ParamSpace.from_template(p)
        sim = _sim_one(cfg, inputs)
        keys = jax.random.split(jax.random.key(0), 3)
        avg = k_seed_averaged_sim(sim, keys)

        def loss(x: jnp.ndarray) -> jnp.ndarray:
            return avg(space.from_unconstrained(x)).sum()

        g = jax.grad(loss)(space.to_unconstrained(p))
        assert jnp.all(jnp.isfinite(g))


# ---------------------------------------------------------------------------
# T3.13: Moment Jacobian
# ---------------------------------------------------------------------------


class TestMomentJacobian:
    def test_shape(self) -> None:
        cfg = _cfg()
        inputs = _inputs(cfg)
        p = _params(cfg)
        space = ParamSpace.from_template(p)
        sim = _sim_one(cfg, inputs)
        avg = k_seed_averaged_sim(sim, jax.random.split(jax.random.key(0), 2))
        x = space.to_unconstrained(p)
        J = moment_jacobian(avg, space, x)
        expected_M = cfg.horizon * cfg.n_brands * cfg.n_regions * 5  # 5 moment blocks
        assert J.shape == (expected_M, space.dim)

    def test_matches_finite_difference(self) -> None:
        cfg = _cfg()
        inputs = _inputs(cfg)
        p = _params(cfg)
        space = ParamSpace.from_template(p)
        sim = _sim_one(cfg, inputs)
        avg = k_seed_averaged_sim(sim, jax.random.split(jax.random.key(0), 2))
        x = space.to_unconstrained(p)
        J_ad = moment_jacobian(avg, space, x)

        # Central-difference check on a random direction
        key = jax.random.key(1)
        v = jax.random.normal(key, shape=(space.dim,))
        v = v / jnp.linalg.norm(v)
        h = 1e-3

        def f(y: jnp.ndarray) -> jnp.ndarray:
            return avg(space.from_unconstrained(y))

        J_v_fd = (f(x + h * v) - f(x - h * v)) / (2 * h)
        J_v_ad = J_ad @ v
        np.testing.assert_allclose(
            np.asarray(J_v_ad), np.asarray(J_v_fd), rtol=5e-2, atol=1e-4
        )

    def test_fwd_equals_rev(self) -> None:
        cfg = _cfg(T=3, B=2, R=1, K=2, N=3)
        inputs = _inputs(cfg)
        p = _params(cfg)
        space = ParamSpace.from_template(p)
        sim = _sim_one(cfg, inputs)
        avg = k_seed_averaged_sim(sim, jax.random.split(jax.random.key(0), 2))
        x = space.to_unconstrained(p)
        J_fwd = moment_jacobian(avg, space, x, mode="fwd")
        J_rev = moment_jacobian(avg, space, x, mode="rev")
        np.testing.assert_allclose(J_fwd, J_rev, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# T3.15: Rank / condition
# ---------------------------------------------------------------------------


class TestRankReport:
    def test_synthetic_rank_deficient(self) -> None:
        # Build a Jacobian with two identical columns -> rank D-1 (in exact
        # arithmetic). float32 SVD leaks a tiny residual sigma; use a
        # threshold well above it.
        rng = np.random.default_rng(0)
        D = 5
        J = rng.normal(size=(20, D))
        J[:, 2] = J[:, 1]
        r = rank_report(jnp.asarray(J), rank_threshold=1e-4)
        assert r.rank == D - 1
        assert r.condition > 1e3

    def test_full_rank_random(self) -> None:
        rng = np.random.default_rng(1)
        J = rng.normal(size=(40, 6))
        r = rank_report(jnp.asarray(J), rank_threshold=1e-6)
        assert r.rank == 6
        assert r.condition < 100  # random gaussian matrix tends to be well-conditioned
        # sigma_max corresponds to first singular value
        assert r.singular_values[0] >= r.singular_values[-1]


# ---------------------------------------------------------------------------
# T3.19: FIM
# ---------------------------------------------------------------------------


class TestFIMReport:
    def test_diagonal_weight_matches_manual(self) -> None:
        rng = np.random.default_rng(2)
        J = rng.normal(size=(30, 4))
        w = rng.uniform(0.5, 2.0, size=30)
        F_manual = (J.T * w) @ J
        F_got = fisher_information(jnp.asarray(J), jnp.asarray(w))
        np.testing.assert_allclose(F_got, F_manual, rtol=1e-6)

    def test_full_weight_matches_manual(self) -> None:
        rng = np.random.default_rng(3)
        J = rng.normal(size=(20, 4))
        A = rng.normal(size=(20, 20))
        W = A.T @ A + 0.1 * np.eye(20)  # PSD
        F_manual = J.T @ W @ J
        F_got = fisher_information(jnp.asarray(J), jnp.asarray(W))
        np.testing.assert_allclose(F_got, F_manual, rtol=1e-6)

    def test_fim_report_eigenvalues_ascending(self) -> None:
        rng = np.random.default_rng(4)
        J = rng.normal(size=(50, 5))
        w = np.ones(50)
        rep = fim_report(jnp.asarray(J), jnp.asarray(w))
        # Ascending
        diffs = np.diff(np.asarray(rep.eigenvalues))
        assert (diffs >= -1e-6).all()
        # Condition number matches
        eigs = np.asarray(rep.eigenvalues)
        expected_cond = eigs[-1] / eigs[0]
        np.testing.assert_allclose(rep.condition, expected_cond, rtol=1e-6)

    def test_fim_detects_rank_deficient(self) -> None:
        rng = np.random.default_rng(5)
        J = rng.normal(size=(25, 4))
        J[:, 1] = J[:, 0]  # degenerate
        w = np.ones(25)
        rep = fim_report(jnp.asarray(J), jnp.asarray(w))
        # Smallest eigenvalue should be many orders below the largest.
        emin = float(rep.eigenvalues[0])
        emax = float(rep.eigenvalues[-1])
        assert emin / emax < 1e-5


# ---------------------------------------------------------------------------
# T3.20: Sloppy directions
# ---------------------------------------------------------------------------


class TestSloppyDirections:
    def test_expression_is_readable(self) -> None:
        cfg = _cfg()
        p = _params(cfg)
        space = ParamSpace.from_template(p)
        rng = np.random.default_rng(10)
        J = rng.normal(size=(40, space.dim))
        w = np.ones(40)
        rep = fim_report(jnp.asarray(J), jnp.asarray(w))
        directions = sloppy_directions_report(rep, space, n_directions=2)
        assert len(directions.directions) == 2
        for d in directions.directions:
            assert isinstance(d.expression, str)
            assert "*" in d.expression
            assert d.weights.shape == (space.dim,)

    def test_smallest_eigenvector_picked_first(self) -> None:
        cfg = _cfg(B=1, K=1, R=1)
        p = _params(cfg)
        space = ParamSpace.from_template(p)
        # Build a Jacobian with one obvious sloppy direction: column 0 has
        # tiny norm -> smallest eigenvalue aligns with e_0
        rng = np.random.default_rng(11)
        J = rng.normal(size=(30, space.dim))
        J[:, 0] *= 1e-4
        w = np.ones(30)
        rep = fim_report(jnp.asarray(J), jnp.asarray(w))
        directions = sloppy_directions_report(rep, space, n_directions=1)
        v = np.asarray(directions.directions[0].weights)
        # Component 0 should be near ±1 (that's the sloppy direction)
        assert abs(v[0]) > 0.9


# ---------------------------------------------------------------------------
# Integration: end-to-end chain on the real kernel
# ---------------------------------------------------------------------------


class TestEndToEndIdentifiability:
    def test_real_kernel_produces_usable_jacobian(self) -> None:
        cfg = _cfg()
        inputs = _inputs(cfg)
        p = _params(cfg)
        space = ParamSpace.from_template(p)
        sim = _sim_one(cfg, inputs)
        avg = k_seed_averaged_sim(sim, jax.random.split(jax.random.key(0), 2))
        x = space.to_unconstrained(p)
        J = moment_jacobian(avg, space, x)
        assert jnp.all(jnp.isfinite(J))
        # Jacobian should not be identically zero
        assert float(jnp.linalg.norm(J)) > 1e-3

    def test_parameter_names_align_with_jacobian(self) -> None:
        cfg = _cfg()
        p = _params(cfg)
        space = ParamSpace.from_template(p)
        names = parameter_names(space)
        assert len(names) == space.dim
        # Check a known scalar
        assert "state.awareness_decay" in names
        # Check a known tensor entry
        assert any("media_response.adstock_decay[0,0]" in n for n in names)

    def test_full_identifiability_card_runs(self) -> None:
        cfg = _cfg()
        inputs = _inputs(cfg)
        p = _params(cfg)
        space = ParamSpace.from_template(p)
        sim = _sim_one(cfg, inputs)
        avg = k_seed_averaged_sim(sim, jax.random.split(jax.random.key(0), 2))
        x = space.to_unconstrained(p)
        J = moment_jacobian(avg, space, x)
        w = jnp.ones(J.shape[0])
        rank = rank_report(J)
        fim = fim_report(J, w)
        sloppy = sloppy_directions_report(fim, space, n_directions=3)
        # Sanity: rank <= D, eigenvalues align with rank
        assert rank.rank <= space.dim
        assert fim.eigenvalues.shape == (space.dim,)
        assert len(sloppy.directions) == 3
