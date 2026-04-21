"""Tests for BlackJAX NUTS (T3.28) + posterior artifact writer (T3.29)."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from abm.calibration.hmc import HMCConfig, run_nuts
from abm.calibration.sbi import (
    effective_sample_size,
    gelman_rubin_rhat,
    summarise_posterior,
    write_posterior_artifacts,
)


# ---------------------------------------------------------------------------
# NUTS on an isotropic 2D normal (analytic truth)
# ---------------------------------------------------------------------------


class TestNUTS:
    def test_samples_shape_and_finite(self) -> None:
        def log_p(x: jnp.ndarray) -> jnp.ndarray:
            # N(0, I) in 2D
            return -0.5 * jnp.sum(x * x)

        result = run_nuts(
            log_p,
            jnp.zeros(2),
            key=jax.random.key(0),
            config=HMCConfig(n_warmup=200, n_samples=500),
        )
        assert result.samples.shape == (500, 2)
        assert bool(jnp.all(jnp.isfinite(result.samples)))
        assert 0.3 < result.acceptance_rate <= 1.0

    def test_recovers_gaussian_moments(self) -> None:
        def log_p(x: jnp.ndarray) -> jnp.ndarray:
            return -0.5 * jnp.sum(x * x)

        result = run_nuts(
            log_p,
            jnp.zeros(3),
            key=jax.random.key(1),
            config=HMCConfig(n_warmup=500, n_samples=1500),
        )
        sample_mean = np.asarray(result.samples).mean(axis=0)
        sample_std = np.asarray(result.samples).std(axis=0)
        np.testing.assert_allclose(sample_mean, np.zeros(3), atol=0.15)
        np.testing.assert_allclose(sample_std, np.ones(3), atol=0.15)

    def test_no_divergences_on_easy_target(self) -> None:
        def log_p(x: jnp.ndarray) -> jnp.ndarray:
            return -0.5 * jnp.sum(x * x)

        result = run_nuts(
            log_p, jnp.zeros(2),
            key=jax.random.key(2),
            config=HMCConfig(n_warmup=200, n_samples=400),
        )
        assert result.divergences == 0


# ---------------------------------------------------------------------------
# ESS / R-hat
# ---------------------------------------------------------------------------


class TestDiagnostics:
    def test_ess_high_for_iid_samples(self) -> None:
        rng = np.random.default_rng(0)
        samples = rng.standard_normal(1000)
        ess = effective_sample_size(samples)
        # Near-i.i.d. samples should give ESS close to N
        assert ess > 500

    def test_ess_low_for_highly_autocorrelated(self) -> None:
        rng = np.random.default_rng(1)
        n = 1000
        x = np.zeros(n)
        x[0] = rng.standard_normal()
        # Strong AR(1)
        for i in range(1, n):
            x[i] = 0.99 * x[i - 1] + 0.1 * rng.standard_normal()
        ess = effective_sample_size(x)
        assert ess < 100

    def test_rhat_near_one_for_well_mixed_chains(self) -> None:
        rng = np.random.default_rng(2)
        # 4 chains, 500 samples, 3 dims, all drawn from N(0, 1)
        chains = rng.standard_normal(size=(4, 500, 3))
        rhat = gelman_rubin_rhat(chains)
        assert rhat.shape == (3,)
        # Well-mixed chains give R-hat close to 1.0
        assert float(rhat.max()) < 1.1

    def test_rhat_high_for_disagreeing_chains(self) -> None:
        rng = np.random.default_rng(3)
        # 3 chains centred at -5, 0, 5 -> large between-chain variance
        offsets = np.array([-5.0, 0.0, 5.0])[:, None, None]
        chains = rng.standard_normal(size=(3, 500, 2)) + offsets
        rhat = gelman_rubin_rhat(chains)
        assert float(rhat.max()) > 1.5


# ---------------------------------------------------------------------------
# Artifact writer
# ---------------------------------------------------------------------------


class TestArtifactWriter:
    def test_summarise_posterior_shapes(self) -> None:
        rng = np.random.default_rng(4)
        samples = rng.standard_normal(size=(200, 3))
        summaries = summarise_posterior(samples, ("a", "b", "c"))
        assert len(summaries) == 3
        for s in summaries:
            assert abs(s.mean) < 0.5
            assert 0.5 < s.std < 2.0
            assert s.q05 < s.q50 < s.q95

    def test_write_artifacts_roundtrip(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(5)
        samples = rng.standard_normal(size=(200, 2)).astype(np.float64)
        manifest = write_posterior_artifacts(
            samples, ("theta0", "theta1"),
            run_dir=tmp_path / "run_abc",
            source="sbi",
            training_n_pairs=1000,
        )
        # Parquet exists and round-trips
        df = pd.read_parquet(tmp_path / "run_abc" / "posterior.parquet")
        assert df.shape == (200, 2)
        assert list(df.columns) == ["theta0", "theta1"]
        # Manifest exists and parses
        with (tmp_path / "run_abc" / "posterior_manifest.json").open() as f:
            payload = json.load(f)
        assert payload["n_samples"] == 200
        assert payload["dim"] == 2
        assert payload["source"] == "sbi"
        assert payload["training_n_pairs"] == 1000
        assert len(payload["summaries"]) == 2
        assert manifest.rhat is None  # no chains supplied

    def test_write_artifacts_with_chains_reports_rhat(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(6)
        chains = rng.standard_normal(size=(4, 250, 2))
        samples = chains.reshape(-1, 2)
        manifest = write_posterior_artifacts(
            samples, ("a", "b"),
            run_dir=tmp_path / "run_def",
            source="hmc",
            chains=chains,
        )
        assert manifest.rhat is not None
        assert len(manifest.rhat) == 2
        for r in manifest.rhat:
            assert r < 1.1
