"""End-to-end SBI training + artifact tests (T3.26)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
_sbi = pytest.importorskip("sbi")

from abm.calibration.sbi import (  # noqa: E402
    SNPEConfig,
    load_posterior_pkl,
    sample_posterior,
    save_posterior_pkl,
    save_samples_parquet,
    train_snpe,
)


# ---------------------------------------------------------------------------
# Toy setup: x = theta + small Gaussian noise in 2D
# ---------------------------------------------------------------------------


def _toy_training_data(
    n: int = 400, d: int = 2, *, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    low = -2 * np.ones(d)
    high = 2 * np.ones(d)
    theta = rng.uniform(low, high, size=(n, d)).astype(np.float32)
    x = theta + 0.1 * rng.standard_normal(size=(n, d)).astype(np.float32)
    return theta, x, low, high


@pytest.fixture(scope="module")
def trained_posterior():
    theta, x, low, high = _toy_training_data(n=400, d=2)
    cfg = SNPEConfig(
        max_epochs=40,
        hidden_features=30,
        num_transforms=3,
        stop_after_epochs=10,
    )
    return train_snpe(
        theta,
        x,
        parameter_names=("theta0", "theta1"),
        prior_low=low,
        prior_high=high,
        config=cfg,
    )


# ---------------------------------------------------------------------------
# Training + metadata
# ---------------------------------------------------------------------------


class TestTrainSNPE:
    def test_returns_posterior_with_metadata(self, trained_posterior) -> None:
        assert trained_posterior.dim == 2
        assert trained_posterior.parameter_names == ("theta0", "theta1")
        assert trained_posterior.n_training_pairs == 400

    def test_rejects_shape_mismatch(self) -> None:
        theta = np.zeros((10, 3))
        x = np.zeros((10, 4))
        with pytest.raises(ValueError, match="parameter_names length"):
            train_snpe(
                theta, x,
                parameter_names=("a", "b"),
                prior_low=np.zeros(3),
                prior_high=np.ones(3),
                config=SNPEConfig(max_epochs=1),
            )

    def test_rejects_mismatched_N(self) -> None:
        with pytest.raises(ValueError, match="must have same N"):
            train_snpe(
                np.zeros((10, 2)),
                np.zeros((11, 3)),
                parameter_names=("a", "b"),
                prior_low=np.zeros(2),
                prior_high=np.ones(2),
                config=SNPEConfig(max_epochs=1),
            )


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


class TestSamplePosterior:
    def test_sample_shape_and_finite(self, trained_posterior) -> None:
        x_obs = np.array([0.5, -0.5], dtype=np.float32)
        samples = sample_posterior(trained_posterior, x_obs, n_samples=200)
        assert samples.shape == (200, 2)
        assert np.all(np.isfinite(samples))

    def test_posterior_shifts_with_x_obs(self, trained_posterior) -> None:
        # End-to-end signal check: the posterior at two distinct x_obs values
        # should produce materially different sample clouds. Exact
        # concentration depends on training budget; with the lightweight
        # defaults here we only require that conditioning does *something*.
        x_a = np.array([1.0, -1.0], dtype=np.float32)
        x_b = np.array([-1.0, 1.0], dtype=np.float32)
        mean_a = sample_posterior(trained_posterior, x_a, n_samples=400).mean(axis=0)
        mean_b = sample_posterior(trained_posterior, x_b, n_samples=400).mean(axis=0)
        # Means should differ across the two conditions (posterior is not
        # collapsed to the prior centre regardless of x_obs).
        assert float(np.linalg.norm(mean_a - mean_b)) > 0.3, (
            f"posterior did not respond to x_obs change: {mean_a} vs {mean_b}"
        )


# ---------------------------------------------------------------------------
# Artifacts (pickle round-trip, parquet)
# ---------------------------------------------------------------------------


class TestArtifacts:
    def test_posterior_pickle_roundtrip(
        self, trained_posterior, tmp_path: Path
    ) -> None:
        p = tmp_path / "posterior.pkl"
        save_posterior_pkl(trained_posterior, p)
        loaded = load_posterior_pkl(p)
        assert loaded.dim == trained_posterior.dim
        assert loaded.parameter_names == trained_posterior.parameter_names
        # Can still sample after restore
        x_obs = np.array([0.0, 0.0], dtype=np.float32)
        samples = sample_posterior(loaded, x_obs, n_samples=50)
        assert samples.shape == (50, 2)
        assert np.all(np.isfinite(samples))

    def test_samples_parquet_roundtrip(self, tmp_path: Path) -> None:
        samples = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
        names = ("a", "b")
        p = tmp_path / "samples.parquet"
        save_samples_parquet(samples, names, p)
        df = pd.read_parquet(p)
        assert list(df.columns) == list(names)
        assert df.shape == (3, 2)
        np.testing.assert_allclose(df.values, samples)

    def test_parquet_rejects_name_mismatch(self, tmp_path: Path) -> None:
        samples = np.zeros((3, 2))
        with pytest.raises(ValueError, match="parameter_names"):
            save_samples_parquet(samples, ("a", "b", "c"), tmp_path / "x.parquet")


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------


class TestSNPEConfig:
    def test_defaults_sensible(self) -> None:
        cfg = SNPEConfig()
        assert cfg.max_epochs > 0
        assert cfg.learning_rate > 0
        assert cfg.density_estimator in ("maf", "nsf", "mdn")
