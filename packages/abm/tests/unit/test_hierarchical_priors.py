"""Tests for the hierarchical prior sampler."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from abm.calibration.priors import hierarchical_prior_model, sample_params
from abm.config.models import (
    BetaPrior,
    LogNormalPrior,
    NormalPrior,
    ParameterPriors,
    UniformPrior,
)
from abm.kernel.types import KernelConfig, Params


def _cfg(B: int = 3, R: int = 4, K: int = 2, M: int = 1) -> KernelConfig:
    return KernelConfig(
        horizon=4,
        time_step="week",
        n_brands=B,
        n_regions=R,
        n_products=1,
        n_channels=K,
        n_agents=8,
        n_macro=M,
        brand_names=tuple(f"b_{i}" for i in range(B)),
        region_names=tuple(f"r_{i}" for i in range(R)),
        product_names=("default",),
        channel_names=tuple(f"c_{i}" for i in range(K)),
    )


def _priors() -> ParameterPriors:
    return ParameterPriors()


def test_single_draw_has_correct_shapes() -> None:
    cfg = _cfg(B=3, R=4, K=2, M=1)
    params = hierarchical_prior_model(jax.random.PRNGKey(0), cfg, _priors())
    assert isinstance(params, Params)
    assert params.media_response.adstock_decay.shape == (3, 2)
    assert params.media_response.hill_shape.shape == (3, 2)
    assert params.hierarchical.purchase_gain_brand_offset.shape == (3,)
    assert params.hierarchical.purchase_gain_region_offset.shape == (4,)
    assert params.macro_kappa.shape == (1,)


def test_batched_sampling_shape() -> None:
    cfg = _cfg(B=2, R=2, K=2, M=1)
    batched = sample_params(jax.random.PRNGKey(0), cfg, _priors(), n_samples=5)
    # Every leaf gets a leading sample axis.
    assert batched.media_response.adstock_decay.shape == (5, 2, 2)
    assert batched.state.awareness_decay.shape == (5,)
    assert batched.hierarchical.purchase_gain_brand_offset.shape == (5, 2)


def test_draws_are_distinct_across_seeds() -> None:
    cfg = _cfg()
    a = hierarchical_prior_model(jax.random.PRNGKey(1), cfg, _priors())
    b = hierarchical_prior_model(jax.random.PRNGKey(2), cfg, _priors())
    assert not jnp.array_equal(a.state.awareness_decay, b.state.awareness_decay)


def test_draws_are_identical_same_seed() -> None:
    cfg = _cfg()
    a = hierarchical_prior_model(jax.random.PRNGKey(42), cfg, _priors())
    b = hierarchical_prior_model(jax.random.PRNGKey(42), cfg, _priors())
    assert jnp.array_equal(a.state.awareness_decay, b.state.awareness_decay)
    assert jnp.array_equal(
        a.media_response.adstock_decay, b.media_response.adstock_decay
    )


def test_single_brand_single_region_collapses() -> None:
    """B = 1, R = 1 gives degenerate plates; shapes remain stable."""
    cfg = _cfg(B=1, R=1, K=2, M=1)
    p = hierarchical_prior_model(jax.random.PRNGKey(0), cfg, _priors())
    assert p.media_response.adstock_decay.shape == (1, 2)
    assert p.hierarchical.purchase_gain_brand_offset.shape == (1,)
    assert p.hierarchical.purchase_gain_region_offset.shape == (1,)


def test_draws_respect_prior_support() -> None:
    """Adstock from Beta prior stays in [0, 1]; hill_shape from LogNormal > 0."""
    cfg = _cfg()
    # Large sample to check support empirically.
    batched = sample_params(jax.random.PRNGKey(0), cfg, _priors(), n_samples=200)
    assert jnp.all(batched.media_response.adstock_decay >= 0.0)
    assert jnp.all(batched.media_response.adstock_decay <= 1.0)
    assert jnp.all(batched.media_response.hill_shape > 0.0)
    assert jnp.all(batched.media_response.hill_half_sat > 0.0)


def test_uniform_prior_respected_when_configured() -> None:
    """Overriding a state prior to Uniform(0.1, 0.2) constrains the support."""
    priors = ParameterPriors().model_copy(
        update={
            "state": ParameterPriors().state.model_copy(
                update={"awareness_decay": UniformPrior(low=0.1, high=0.2)}
            ),
        }
    )
    cfg = _cfg()
    batched = sample_params(jax.random.PRNGKey(0), cfg, priors, n_samples=100)
    assert jnp.all(batched.state.awareness_decay >= 0.1 - 1e-5)
    assert jnp.all(batched.state.awareness_decay <= 0.2 + 1e-5)


def test_dispatch_handles_all_prior_kinds() -> None:
    """The _as_dist dispatch must handle all four prior kinds."""
    priors = ParameterPriors().model_copy(
        update={
            "state": ParameterPriors().state.model_copy(
                update={
                    "awareness_decay": UniformPrior(low=0.0, high=1.0),
                    "consideration_gain": NormalPrior(loc=0.5, scale=0.1),
                    "purchase_gain": LogNormalPrior(loc=-1.0, scale=0.3),
                    "fatigue_saturation": BetaPrior(alpha=2.0, beta=5.0),
                }
            ),
        }
    )
    cfg = _cfg()
    p = hierarchical_prior_model(jax.random.PRNGKey(0), cfg, priors)
    # All four draws should be finite
    for val in (
        p.state.awareness_decay,
        p.state.consideration_gain,
        p.state.purchase_gain,
        p.state.fatigue_saturation,
    ):
        assert jnp.isfinite(val)
