"""Hierarchical priors over structural parameters.

Partial pooling across brand x region is the default, not an add-on. When
``B == 1`` the brand plate collapses trivially and the model behaves like
a flat prior; same for ``R == 1``.

**Implementation note.** NumPyro 0.20 is currently incompatible with
JAX >= 0.10 (it imports removed private primitives). For P1 we draw
from the priors using pure ``jax.random`` so the kernel has a working,
autodiff-ready prior sampler *today*. The NumPyro path (needed for MCMC
in T3.28) comes back once the version pin can be resolved — the
:func:`sample_params` signature is stable so downstream SBI / HM (T3.23,
T3.26) won't need to change.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from abm.config.models import (
    BetaPrior,
    LogNormalPrior,
    NormalPrior,
    ParameterPriors,
    Prior,
    UniformPrior,
)
from abm.kernel.types import (
    ChoiceParams,
    HierarchicalParams,
    KernelConfig,
    MediaResponseParams,
    Params,
    StateParams,
)

# ---------------------------------------------------------------------------
# Prior -> scalar sampler
# ---------------------------------------------------------------------------


def _sampler(prior: Prior) -> Callable[[PRNGKeyArray, tuple[int, ...]], Float[Array, "..."]]:
    """Return a function ``(key, shape) -> array`` that draws ``shape`` samples."""
    if isinstance(prior, UniformPrior):
        low, high = float(prior.low), float(prior.high)
        def u(key: PRNGKeyArray, shape: tuple[int, ...]) -> jax.Array:
            return jax.random.uniform(key, shape, minval=low, maxval=high, dtype=jnp.float32)
        return u

    if isinstance(prior, NormalPrior):
        loc, scale = float(prior.loc), float(prior.scale)
        def n(key: PRNGKeyArray, shape: tuple[int, ...]) -> jax.Array:
            return loc + scale * jax.random.normal(key, shape, dtype=jnp.float32)
        return n

    if isinstance(prior, LogNormalPrior):
        loc, scale = float(prior.loc), float(prior.scale)
        def ln(key: PRNGKeyArray, shape: tuple[int, ...]) -> jax.Array:
            z = jax.random.normal(key, shape, dtype=jnp.float32)
            return jnp.exp(loc + scale * z)
        return ln

    if isinstance(prior, BetaPrior):
        a, b = float(prior.alpha), float(prior.beta)
        def be(key: PRNGKeyArray, shape: tuple[int, ...]) -> jax.Array:
            return jax.random.beta(key, a, b, shape=shape, dtype=jnp.float32)
        return be

    raise TypeError(f"unknown Prior kind: {type(prior).__name__}")


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def _sample_state(key: PRNGKeyArray, priors: ParameterPriors) -> StateParams:
    k1, k2, k3, k4 = jax.random.split(key, 4)
    return StateParams(
        awareness_decay=_sampler(priors.state.awareness_decay)(k1, ()),
        consideration_gain=_sampler(priors.state.consideration_gain)(k2, ()),
        purchase_gain=_sampler(priors.state.purchase_gain)(k3, ()),
        fatigue_saturation=_sampler(priors.state.fatigue_saturation)(k4, ()),
    )


def _sample_choice(key: PRNGKeyArray, priors: ParameterPriors) -> ChoiceParams:
    k1, k2 = jax.random.split(key, 2)
    return ChoiceParams(
        mnl_scale=_sampler(priors.choice.mnl_scale)(k1, ()),
        outside_option_intercept=_sampler(priors.choice.outside_option_intercept)(k2, ()),
    )


def _sample_media(
    key: PRNGKeyArray,
    priors: ParameterPriors,
    channel_names: tuple[str, ...],
    n_brands: int,
) -> MediaResponseParams:
    """Per-(brand, channel) media response params; shape ``[B K]``."""
    n_channels = len(channel_names)
    # Three sub-streams: adstock / shape / half-sat. Within each, one key per channel.
    k_ad, k_shape, k_half = jax.random.split(key, 3)
    k_ad_per_ch = jax.random.split(k_ad, n_channels)
    k_shape_per_ch = jax.random.split(k_shape, n_channels)
    k_half_per_ch = jax.random.split(k_half, n_channels)

    default_adstock: Prior = BetaPrior(alpha=2.0, beta=3.0)
    default_shape: Prior = LogNormalPrior(loc=0.4, scale=0.3)
    default_half_sat: Prior = LogNormalPrior(loc=0.0, scale=0.5)

    adstock_cols: list[jax.Array] = []
    shape_cols: list[jax.Array] = []
    half_cols: list[jax.Array] = []
    for k, ch in enumerate(channel_names):
        p_a = priors.media_response.adstock_decay.get(ch, default_adstock)
        p_s = priors.media_response.hill_shape.get(ch, default_shape)
        p_h = priors.media_response.hill_half_sat.get(ch, default_half_sat)
        adstock_cols.append(_sampler(p_a)(k_ad_per_ch[k], (n_brands,)))
        shape_cols.append(_sampler(p_s)(k_shape_per_ch[k], (n_brands,)))
        half_cols.append(_sampler(p_h)(k_half_per_ch[k], (n_brands,)))

    return MediaResponseParams(
        adstock_decay=jnp.stack(adstock_cols, axis=1),
        hill_shape=jnp.stack(shape_cols, axis=1),
        hill_half_sat=jnp.stack(half_cols, axis=1),
    )


def _sample_hierarchical(
    key: PRNGKeyArray,
    priors: ParameterPriors,
    n_brands: int,
    n_regions: int,
) -> HierarchicalParams:
    """Non-centred parameterisation: sample raw N(0, 1), scale by learned pool SDs.

    Non-centred form mixes much better under HMC (funnels disappear when the
    pool SD approaches zero). For forward prior sampling the parameterisation
    is mathematically irrelevant but we stay consistent for the MCMC path.
    """
    k_bsd, k_rsd, k_braw, k_rraw = jax.random.split(key, 4)
    brand_sd = _sampler(priors.hierarchical.purchase_gain_brand_pool_sd)(k_bsd, ())
    region_sd = _sampler(priors.hierarchical.purchase_gain_region_pool_sd)(k_rsd, ())
    raw_b = jax.random.normal(k_braw, (n_brands,), dtype=jnp.float32)
    raw_r = jax.random.normal(k_rraw, (n_regions,), dtype=jnp.float32)
    return HierarchicalParams(
        purchase_gain_brand_offset=raw_b * brand_sd,
        purchase_gain_region_offset=raw_r * region_sd,
        purchase_gain_brand_pool_sd=brand_sd,
        purchase_gain_region_pool_sd=region_sd,
    )


# ---------------------------------------------------------------------------
# Top-level sampler
# ---------------------------------------------------------------------------


def hierarchical_prior_model(
    key: PRNGKeyArray,
    cfg: KernelConfig,
    priors: ParameterPriors,
) -> Params:
    """Draw a single :class:`Params` from the prior.

    Deterministic given ``key`` -- same key produces the same draw
    (verified in :mod:`tests.unit.test_hierarchical_priors`).
    """
    k_state, k_choice, k_media, k_hier, k_macro = jax.random.split(key, 5)
    return Params(
        state=_sample_state(k_state, priors),
        choice=_sample_choice(k_choice, priors),
        media_response=_sample_media(k_media, priors, cfg.channel_names, cfg.n_brands),
        hierarchical=_sample_hierarchical(k_hier, priors, cfg.n_brands, cfg.n_regions),
        macro_kappa=jax.random.normal(k_macro, (cfg.n_macro,), dtype=jnp.float32),
    )


def sample_params(
    key: PRNGKeyArray,
    cfg: KernelConfig,
    priors: ParameterPriors,
    n_samples: int,
) -> Params:
    """Batched prior sampler. Leaves have a leading ``n_samples`` axis.

    Output is ready for ``jax.vmap(run_kernel)`` over the batch axis --
    used by HM (T3.23) to fill a wave and by SBI (T3.26) for the training
    simulation budget.
    """
    keys = jax.random.split(key, n_samples)
    return jax.vmap(lambda k: hierarchical_prior_model(k, cfg, priors))(keys)


__all__ = [
    "hierarchical_prior_model",
    "sample_params",
]
