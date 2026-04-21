"""Tests for observation-model families."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from abm.observation import Binomial, LogitNormal, LogNormal, Multinomial


def test_binomial_closed_form_moments() -> None:
    n = jnp.array([10.0, 100.0, 1000.0])
    logit_p = jnp.array([-1.0, 0.0, 2.0])
    fam = Binomial(n=n, logit_p=logit_p)
    p = jax.nn.sigmoid(logit_p)
    np.testing.assert_allclose(fam.mean(), n * p, rtol=1e-6)
    np.testing.assert_allclose(fam.variance(), n * p * (1.0 - p), rtol=1e-6)


def test_binomial_log_prob_matches_scipy() -> None:
    from scipy.stats import binom

    n = jnp.array([20.0])
    p = jnp.array([0.3])
    logit_p = jnp.log(p / (1.0 - p))
    fam = Binomial(n=n, logit_p=logit_p)
    for y in (0.0, 5.0, 10.0, 20.0):
        expected = binom.logpmf(y, int(n[0]), float(p[0]))
        got = float(fam.log_prob(jnp.array([y]))[0])
        np.testing.assert_allclose(got, expected, atol=1e-5)


def test_binomial_log_prob_differentiable() -> None:
    n = jnp.array([50.0])
    y = jnp.array([12.0])

    def loss(logit_p: jnp.ndarray) -> jnp.ndarray:
        return -Binomial(n=n, logit_p=logit_p).log_prob(y).sum()

    g = jax.grad(loss)(jnp.array([0.1]))
    assert jnp.all(jnp.isfinite(g))


def test_binomial_sample_shape_and_bounds() -> None:
    key = jax.random.key(0)
    fam = Binomial(n=jnp.full((4,), 30.0), logit_p=jnp.zeros(4))
    draws = jnp.stack([fam.sample(k) for k in jax.random.split(key, 200)])
    # Bounded in [0, n]
    assert jnp.all(draws >= 0) and jnp.all(draws <= 30)
    # Mean close to n * p = 15
    np.testing.assert_allclose(draws.mean(), 15.0, atol=1.0)


def test_lognormal_closed_form_moments() -> None:
    mu = jnp.array([0.0, 1.0, -0.5])
    log_sigma = jnp.log(jnp.array([0.5, 1.0, 0.25]))
    fam = LogNormal(mu=mu, log_sigma=log_sigma)
    s = jnp.exp(log_sigma)
    expected_mean = jnp.exp(mu + 0.5 * s * s)
    expected_var = (jnp.exp(s * s) - 1.0) * jnp.exp(2 * mu + s * s)
    np.testing.assert_allclose(fam.mean(), expected_mean, rtol=1e-6)
    np.testing.assert_allclose(fam.variance(), expected_var, rtol=1e-6)


def test_lognormal_log_prob_normalises() -> None:
    # ∫ p(y) dy = 1 via trapezoidal over a wide range
    fam = LogNormal(mu=jnp.array(0.0), log_sigma=jnp.log(jnp.array(0.3)))
    y = jnp.linspace(0.01, 10.0, 4000)
    pdf = jnp.exp(fam.log_prob(y))
    integral = jnp.trapezoid(pdf, y)
    np.testing.assert_allclose(float(integral), 1.0, atol=1e-3)


def test_lognormal_log_prob_differentiable() -> None:
    y = jnp.array([1.2, 0.8, 2.1])

    def loss(params: tuple[jnp.ndarray, jnp.ndarray]) -> jnp.ndarray:
        mu, log_sigma = params
        return -LogNormal(mu=mu, log_sigma=log_sigma).log_prob(y).sum()

    g = jax.grad(loss)((jnp.array(0.0), jnp.array(0.0)))
    for gi in g:
        assert jnp.all(jnp.isfinite(gi))


def test_logitnormal_mean_matches_monte_carlo() -> None:
    mu = jnp.array([0.0, 1.5, -1.0])
    log_sigma = jnp.log(jnp.array([0.3, 0.8, 0.5]))
    fam = LogitNormal(mu=mu, log_sigma=log_sigma)
    # MC estimate with many draws
    key = jax.random.key(42)
    eps = jax.random.normal(key, shape=(50_000, *mu.shape))
    mc_samples = jax.nn.sigmoid(mu + jnp.exp(log_sigma) * eps)
    mc_mean = mc_samples.mean(axis=0)
    mc_var = mc_samples.var(axis=0)
    np.testing.assert_allclose(fam.mean(), mc_mean, atol=3e-3)
    np.testing.assert_allclose(fam.variance(), mc_var, atol=3e-3)


def test_logitnormal_log_prob_integrates_to_one() -> None:
    fam = LogitNormal(mu=jnp.array(0.2), log_sigma=jnp.log(jnp.array(0.6)))
    y = jnp.linspace(1e-4, 1.0 - 1e-4, 5000)
    pdf = jnp.exp(fam.log_prob(y))
    integral = jnp.trapezoid(pdf, y)
    np.testing.assert_allclose(float(integral), 1.0, atol=5e-3)


def test_logitnormal_log_prob_differentiable() -> None:
    y = jnp.array([0.3, 0.5, 0.7])

    def loss(params: tuple[jnp.ndarray, jnp.ndarray]) -> jnp.ndarray:
        mu, log_sigma = params
        return -LogitNormal(mu=mu, log_sigma=log_sigma).log_prob(y).sum()

    g = jax.grad(loss)((jnp.array(0.0), jnp.array(-0.5)))
    for gi in g:
        assert jnp.all(jnp.isfinite(gi))


def test_multinomial_closed_form_moments() -> None:
    # 3 cells × 4 categories
    n = jnp.array([50.0, 100.0, 200.0])
    logits = jnp.array(
        [
            [0.0, 0.5, -0.5, 1.0],
            [0.1, 0.2, 0.3, 0.4],
            [-1.0, 0.0, 1.0, 2.0],
        ]
    )
    fam = Multinomial(n=n, logits=logits)
    p = jax.nn.softmax(logits, axis=-1)
    np.testing.assert_allclose(fam.mean(), n[:, None] * p, rtol=1e-6)
    np.testing.assert_allclose(fam.variance(), n[:, None] * p * (1 - p), rtol=1e-6)
    # Covariance row-sums should be zero (category sums are deterministic = n)
    cov = fam.covariance()
    row_sum = cov.sum(axis=-1)
    np.testing.assert_allclose(row_sum, jnp.zeros_like(row_sum), atol=1e-5)


def test_multinomial_log_prob_matches_scipy() -> None:
    from scipy.stats import multinomial

    n_val = 30
    logits = jnp.array([0.0, 0.5, -0.5, 1.0])
    p = jax.nn.softmax(logits)
    fam = Multinomial(n=jnp.array(n_val, dtype=jnp.float32), logits=logits)
    for y in ([10, 5, 8, 7], [0, 0, 0, 30], [7, 8, 8, 7]):
        y_arr = jnp.array(y, dtype=jnp.float32)
        expected = multinomial.logpmf(np.array(y), n=n_val, p=np.array(p))
        got = float(fam.log_prob(y_arr))
        np.testing.assert_allclose(got, expected, atol=1e-4)


def test_multinomial_log_prob_differentiable() -> None:
    y = jnp.array([5.0, 10.0, 15.0])

    def loss(logits: jnp.ndarray) -> jnp.ndarray:
        return -Multinomial(n=jnp.array(30.0), logits=logits).log_prob(y)

    g = jax.grad(loss)(jnp.array([0.1, 0.2, -0.1]))
    assert jnp.all(jnp.isfinite(g))


def test_multinomial_sample_sums_to_n() -> None:
    key = jax.random.key(7)
    n = jnp.array([25.0, 40.0])
    logits = jnp.array([[0.0, 1.0, -0.5], [0.5, 0.5, 0.5]])
    fam = Multinomial(n=n, logits=logits)
    draws = fam.sample(key)
    assert draws.shape == (2, 3)
    np.testing.assert_allclose(draws.sum(axis=-1), n, atol=1e-5)


@pytest.mark.parametrize(
    "family",
    [
        Binomial(n=jnp.array(40.0), logit_p=jnp.array(0.25)),
        LogNormal(mu=jnp.array(0.1), log_sigma=jnp.array(-0.3)),
        LogitNormal(mu=jnp.array(-0.2), log_sigma=jnp.array(-0.5)),
    ],
)
def test_scalar_sample_shape(family: object) -> None:
    key = jax.random.key(0)
    draw = family.sample(key)  # type: ignore[attr-defined]
    assert draw.shape == ()
