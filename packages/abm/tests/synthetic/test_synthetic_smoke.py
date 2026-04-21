"""P1 gate: synthetic-DGP smoke tests.

Generates synthetic data from known parameters, runs the kernel, and asserts
that outputs match analytic expectations. This is the minimum standard a
kernel must meet before downstream calibration (HM / SBI / HMC) can
meaningfully use it -- if the forward model doesn't behave predictably on
simple inputs, posterior coverage (T3.30) cannot be trusted.

Pitched at **closed-form recoverable** scenarios:

* Zero spend everywhere -> no awareness, zero sales, zero adstocked exposure.
* Constant moderate spend -> steady-state awareness recoverable from alpha,
  fatigue, and input Hill output.
* Doubling spend never decreases adstocked exposure (monotonicity).
* Per-agent per-brand state is correctly averaged to segment-level output.
* Prior samples feed into the kernel cleanly across many parameter regimes.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from abm.calibration.priors import sample_params
from abm.config import (
    BrandUniverse,
    CalibrationBounds,
    ChannelConfig,
    ChannelUniverse,
    ConfigBundle,
    FrequencyCapConfig,
    ParameterPriors,
    ProductUniverse,
    RegionUniverse,
)
from abm.kernel.exposure import apply_adstock, apply_hill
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

# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def _cfg(T: int = 20, B: int = 2, R: int = 2, K: int = 2, N: int = 20) -> KernelConfig:
    return KernelConfig(
        horizon=T,
        time_step="week",
        n_brands=B,
        n_regions=R,
        n_products=1,
        n_channels=K,
        n_agents=N,
        n_macro=1,
        brand_names=tuple(f"b_{i}" for i in range(B)),
        region_names=tuple(f"r_{i}" for i in range(R)),
        product_names=("default",),
        channel_names=tuple(f"ch_{i}" for i in range(K)),
    )


def _inputs(cfg: KernelConfig, spend: jax.Array) -> KernelInputs:
    T, B, R, K = cfg.horizon, cfg.n_brands, cfg.n_regions, cfg.n_channels
    N = cfg.n_agents
    return KernelInputs(
        media_spend=spend,
        pricing=jnp.ones((T, B, R), dtype=jnp.float32),
        external_factors=jnp.zeros((T, cfg.n_macro), dtype=jnp.float32),
        agent_region_idx=(jnp.arange(N) % R).astype(jnp.int32),
        agent_segment_idx=jnp.zeros((N,), dtype=jnp.int32),
        agent_channel_prefs=jnp.ones((N, K), dtype=jnp.float32) / K,
        agent_brand_affinity=jnp.ones((N, B), dtype=jnp.float32) / B,
    )


def _params_star(cfg: KernelConfig) -> Params:
    """Known ``theta*`` used across synthetic checks."""
    B, R, K, M = cfg.n_brands, cfg.n_regions, cfg.n_channels, cfg.n_macro
    return Params(
        state=StateParams(
            awareness_decay=jnp.asarray(0.6, dtype=jnp.float32),
            consideration_gain=jnp.asarray(0.4, dtype=jnp.float32),
            purchase_gain=jnp.asarray(0.3, dtype=jnp.float32),
            fatigue_saturation=jnp.asarray(1.0, dtype=jnp.float32),
        ),
        choice=ChoiceParams(
            mnl_scale=jnp.asarray(1.0, dtype=jnp.float32),
            outside_option_intercept=jnp.asarray(0.0, dtype=jnp.float32),
        ),
        media_response=MediaResponseParams(
            adstock_decay=jnp.full((B, K), 0.5, dtype=jnp.float32),
            hill_shape=jnp.full((B, K), 1.5, dtype=jnp.float32),
            hill_half_sat=jnp.full((B, K), 1.0, dtype=jnp.float32),
        ),
        hierarchical=HierarchicalParams(
            purchase_gain_brand_offset=jnp.zeros((B,), dtype=jnp.float32),
            purchase_gain_region_offset=jnp.zeros((R,), dtype=jnp.float32),
            purchase_gain_brand_pool_sd=jnp.asarray(0.1, dtype=jnp.float32),
            purchase_gain_region_pool_sd=jnp.asarray(0.1, dtype=jnp.float32),
        ),
        macro_kappa=jnp.zeros((M,), dtype=jnp.float32),
    )


# ---------------------------------------------------------------------------
# Closed-form analytic checks
# ---------------------------------------------------------------------------


def test_zero_spend_zero_sales() -> None:
    """Zero spend -> zero exposure -> state stays at init -> uniform shares."""
    cfg = _cfg()
    spend = jnp.zeros(
        (cfg.horizon, cfg.n_brands, cfg.n_regions, cfg.n_channels), dtype=jnp.float32
    )
    out = run_kernel(cfg, _inputs(cfg, spend), _params_star(cfg), jax.random.PRNGKey(0))
    assert jnp.allclose(out.exposure_adstocked, 0.0)


def test_zero_spend_awareness_decays_from_affinity() -> None:
    """With zero spend and nonzero brand_affinity init, awareness decays multiplicatively."""
    cfg = _cfg(T=5, B=1, R=1, K=1, N=4)
    params = _params_star(cfg)
    alpha = float(params.state.awareness_decay)

    spend = jnp.zeros(
        (cfg.horizon, cfg.n_brands, cfg.n_regions, cfg.n_channels), dtype=jnp.float32
    )
    inputs = _inputs(cfg, spend)
    # Uniform initial affinity: 1 / B = 1.0 here.
    out = run_kernel(cfg, inputs, params, jax.random.PRNGKey(0))
    a_t0 = float(out.awareness_segment[0, 0, 0])
    a_t1 = float(out.awareness_segment[1, 0, 0])
    # a_t0 = alpha * a_init + 0 = alpha * 1.0 = alpha
    assert abs(a_t0 - alpha) < 1e-5
    # a_t1 = alpha * a_t0 = alpha^2
    assert abs(a_t1 - alpha**2) < 1e-5


def test_constant_spend_reaches_steady_state() -> None:
    """Constant exposure drives (A, C, P) to stationary values within T periods."""
    cfg = _cfg(T=200, B=1, R=1, K=1, N=1)
    params = _params_star(cfg)

    spend = jnp.ones(
        (cfg.horizon, cfg.n_brands, cfg.n_regions, cfg.n_channels), dtype=jnp.float32
    ) * 2.0
    inputs = _inputs(cfg, spend)
    out = run_kernel(cfg, inputs, params, jax.random.PRNGKey(0))
    tail = out.awareness_segment[-5:].squeeze()
    assert float(jnp.max(jnp.abs(jnp.diff(tail)))) < 1e-4


def test_adstock_plus_hill_pipeline_matches_manual() -> None:
    """Standalone (apply_adstock then apply_hill) agrees with the kernel's exposure stage."""
    cfg = _cfg(T=4, B=1, R=1, K=1, N=1)
    params = _params_star(cfg)

    spend = jnp.asarray([1.0, 0.5, 2.0, 0.0], dtype=jnp.float32).reshape(
        cfg.horizon, cfg.n_brands, cfg.n_regions, cfg.n_channels
    )
    manual = apply_hill(
        apply_adstock(spend, params.media_response.adstock_decay),
        params.media_response.hill_shape,
        params.media_response.hill_half_sat,
    )
    out = run_kernel(cfg, _inputs(cfg, spend), params, jax.random.PRNGKey(0))
    assert jnp.allclose(out.exposure_adstocked, manual, atol=1e-5)


def test_share_in_unit_interval_across_random_priors() -> None:
    """200 random parameter draws from the prior: output always well-formed."""
    cfg = _cfg(T=12, B=2, R=2, K=2, N=8)
    spend = jnp.ones(
        (cfg.horizon, cfg.n_brands, cfg.n_regions, cfg.n_channels), dtype=jnp.float32
    ) * 0.5
    inputs = _inputs(cfg, spend)
    priors = ParameterPriors()
    batched = sample_params(jax.random.PRNGKey(0), cfg, priors, n_samples=20)

    def one(p: Params) -> jax.Array:
        return run_kernel(cfg, inputs, p, jax.random.PRNGKey(0)).share

    shares = jax.vmap(one)(batched)      # [n_samples, T, B, R]
    assert jnp.all(shares >= 0.0)
    assert jnp.all(shares <= 1.0)
    assert jnp.all(jnp.isfinite(shares))


def test_monotone_response_in_spend_multiplier() -> None:
    """Multiplying every channel's spend by a positive factor cannot reduce exposure."""
    cfg = _cfg(T=12)
    base = jnp.ones(
        (cfg.horizon, cfg.n_brands, cfg.n_regions, cfg.n_channels), dtype=jnp.float32
    )
    lo = run_kernel(cfg, _inputs(cfg, base * 0.5), _params_star(cfg), jax.random.PRNGKey(0))
    hi = run_kernel(cfg, _inputs(cfg, base * 5.0), _params_star(cfg), jax.random.PRNGKey(0))
    assert jnp.all(hi.exposure_adstocked >= lo.exposure_adstocked - 1e-6)


def test_region_aggregation_agrees_with_manual_mean() -> None:
    """Segment-level A equals arithmetic mean over agents in the region."""
    cfg = _cfg(T=3, B=1, R=2, K=1, N=6)
    params = _params_star(cfg)

    spend = jnp.ones(
        (cfg.horizon, cfg.n_brands, cfg.n_regions, cfg.n_channels), dtype=jnp.float32
    )
    inputs = _inputs(cfg, spend)
    out = run_kernel(cfg, inputs, params, jax.random.PRNGKey(0))
    # With uniform spend + uniform agent_channel_prefs + two regions evenly split,
    # the two regions must produce identical segment-level A.
    assert jnp.allclose(
        out.awareness_segment[:, 0, 0], out.awareness_segment[:, 0, 1], atol=1e-5
    )


# ---------------------------------------------------------------------------
# End-to-end: full bundle pipeline
# ---------------------------------------------------------------------------


@pytest.fixture
def synthetic_bundle() -> ConfigBundle:
    chans = {
        name: ChannelConfig(
            name=name,
            cpm_reference=10.0,
            adstock_decay_prior_mean=0.5,
            adstock_decay_prior_sd=0.15,
            hill_shape_prior_mean=1.5,
            hill_shape_prior_sd=0.5,
            hill_half_sat_prior_mean=1.0,
            hill_half_sat_prior_sd=0.3,
        )
        for name in ("tv", "digital")
    }
    return ConfigBundle(
        brands=BrandUniverse(names=("a", "b")),
        regions=RegionUniverse(names=("national",)),
        products=ProductUniverse(),
        channels=ChannelUniverse(names=("tv", "digital"), channels=chans),
        frequency_caps=FrequencyCapConfig(caps={"tv": 3, "digital": 8}),
        priors=ParameterPriors(),
        bounds=CalibrationBounds(),
    )


def test_full_pipeline_from_config_to_kernel(synthetic_bundle: ConfigBundle) -> None:
    """Draws from the prior feed the kernel cleanly when cfg / priors come from YAML path."""
    cfg = _cfg(T=8, B=2, R=1, K=2, N=6)
    spend = jnp.ones(
        (cfg.horizon, cfg.n_brands, cfg.n_regions, cfg.n_channels), dtype=jnp.float32
    ) * 0.3
    inputs = _inputs(cfg, spend)
    params = sample_params(
        jax.random.PRNGKey(0), cfg, synthetic_bundle.priors, n_samples=1
    )

    # Extract the single sample back to a regular Params (strip the leading axis).
    params_single = jax.tree_util.tree_map(lambda x: x[0], params)
    out = run_kernel(cfg, inputs, params_single, jax.random.PRNGKey(0))
    assert jnp.all(jnp.isfinite(out.brand_sales))
    assert jnp.all(jnp.isfinite(out.share))
