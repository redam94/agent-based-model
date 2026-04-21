"""SMM weight matrices: diagonal (first-stage) and efficient (second-stage).

Two weight construction paths:

1. **Analytic diagonal** — for survey cells with panel size ``n``, the variance
   of a sample proportion ``p̂`` is ``p̂(1-p̂)/n``; its inverse is the natural
   SMM weight. For non-survey cells we fall back to an isotropic weight
   (unit, or scaled by observed magnitude).
2. **Efficient full matrix** — ``W = (Ω̂ + λI)⁻¹`` where ``Ω̂`` is the
   covariance of the residuals under block bootstrap at the first-stage θ.
   Hansen-efficient in the GMM sense; in practice nearly always needs a ridge
   (``λ``) because M > T leaves Ω̂ rank-deficient.

Block bootstrap runs on the native ``[T, B, R]`` tensor so temporal
autocorrelation survives the resampling. Flattening happens after.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

__all__ = [
    "analytic_survey_weights",
    "block_bootstrap_residuals",
    "block_bootstrap_tbr",
    "efficient_weight_matrix",
    "first_stage_diagonal_weights",
]


def analytic_survey_weights(
    obs_values: Float[Array, "P"],
    n_panel: Float[Array, "P"],
    *,
    proportion_floor: float = 1e-3,
) -> Float[Array, "P"]:
    """Analytic inverse-variance weight for survey proportions: ``w = n / [p(1-p)]``.

    ``proportion_floor`` clamps ``p`` away from 0 and 1 — 0% and 100% survey
    readouts would otherwise give infinite weight. The floor is applied
    symmetrically: ``p ∈ [floor, 1-floor]``.
    """
    p = jnp.clip(obs_values, proportion_floor, 1.0 - proportion_floor)
    return n_panel / (p * (1.0 - p))


def first_stage_diagonal_weights(
    obs_values: Float[Array, "P"],
    *,
    n_panel: Float[Array, "P"] | None = None,
    is_survey: Bool[Array, "P"] | None = None,
    nonsurvey_scale: Float[Array, "P"] | None = None,
    proportion_floor: float = 1e-3,
) -> Float[Array, "P"]:
    """Assemble a first-stage diagonal weight vector.

    Survey cells (``is_survey=True``) get the analytic inverse-variance
    weight; other cells get ``1 / nonsurvey_scale`` if supplied, else 1.
    When ``n_panel`` / ``is_survey`` are ``None`` the result is isotropic.
    """
    if is_survey is None or n_panel is None:
        base = jnp.ones_like(obs_values)
    else:
        survey_w = analytic_survey_weights(
            obs_values, n_panel, proportion_floor=proportion_floor
        )
        base = jnp.where(is_survey, survey_w, 1.0)
    if nonsurvey_scale is not None:
        scale = jnp.where(
            is_survey if is_survey is not None else jnp.zeros_like(base, dtype=bool),
            1.0,
            1.0 / jnp.clip(nonsurvey_scale, 1e-12),
        )
        base = base * scale
    return base


def block_bootstrap_tbr(
    tensor: Float[Array, "T B R"],
    *,
    block_size: int,
    n_bootstrap: int,
    key: PRNGKeyArray,
) -> Float[Array, "S T B R"]:
    """Moving-block bootstrap on the time axis of a ``[T, B, R]`` tensor.

    We draw ``ceil(T / block_size)`` block starts uniformly from
    ``[0, T - block_size]`` and concatenate them to length exactly ``T``
    (trimmed if the last block overshoots). This preserves within-block
    temporal correlation (adstock carryover, say) and is the standard
    Politis-Romano variant.
    """
    T = tensor.shape[0]
    if block_size < 1 or block_size > T:
        raise ValueError(f"block_size {block_size} must be in [1, {T}]")
    n_blocks = -(-T // block_size)  # ceiling division
    offsets = jnp.arange(block_size)

    def one_sample(sample_key: PRNGKeyArray) -> Float[Array, "T B R"]:
        starts = jax.random.randint(
            sample_key, shape=(n_blocks,), minval=0, maxval=T - block_size + 1
        )
        idx = (starts[:, None] + offsets[None, :]).reshape(-1)[:T]
        return tensor[idx]

    keys = jax.random.split(key, n_bootstrap)
    return jax.vmap(one_sample)(keys)


def block_bootstrap_residuals(
    sim_tbr_blocks: tuple[Float[Array, "T B R"], ...],
    obs_tbr_blocks: tuple[Float[Array, "T B R"], ...],
    presence_tbr_blocks: tuple[Bool[Array, "T B R"], ...],
    idx: Int[Array, "P"],
    *,
    block_size: int,
    n_bootstrap: int,
    key: PRNGKeyArray,
) -> Float[Array, "S P"]:
    """Stack per-block (sim - obs) residuals under block bootstrap, flatten,
    and subset to present indices.

    All blocks are resampled with a *shared* time index so cross-block
    correlations (e.g. share vs sales at the same week) survive. Returns an
    ``(S, P)`` matrix suitable for feeding :func:`efficient_weight_matrix`.
    """
    if not sim_tbr_blocks:
        raise ValueError("No blocks provided")
    T = sim_tbr_blocks[0].shape[0]
    if block_size < 1 or block_size > T:
        raise ValueError(f"block_size {block_size} must be in [1, {T}]")
    n_blocks = -(-T // block_size)
    offsets = jnp.arange(block_size)

    def one_sample(sample_key: PRNGKeyArray) -> Float[Array, "P"]:
        starts = jax.random.randint(
            sample_key, shape=(n_blocks,), minval=0, maxval=T - block_size + 1
        )
        time_idx = (starts[:, None] + offsets[None, :]).reshape(-1)[:T]
        flat_parts: list[Float[Array, "..."]] = []
        for sim_b, obs_b, pres_b in zip(sim_tbr_blocks, obs_tbr_blocks, presence_tbr_blocks, strict=True):
            resid = jnp.where(pres_b[time_idx], sim_b[time_idx] - obs_b[time_idx], 0.0)
            flat_parts.append(resid.reshape(-1))
        flat = jnp.concatenate(flat_parts)
        return flat[idx]

    keys = jax.random.split(key, n_bootstrap)
    return jax.vmap(one_sample)(keys)


def efficient_weight_matrix(
    residual_samples: Float[Array, "S P"],
    *,
    ridge: float = 1e-6,
) -> Float[Array, "P P"]:
    """Second-stage weight matrix ``(Ω̂ + λI)⁻¹``.

    ``Ω̂`` is the sample covariance of the residual samples. When ``S < P``
    (always, in practice — block bootstrap produces far fewer samples than we
    have moments) ``Ω̂`` is rank-deficient and the ridge ``λ`` is not
    optional. ``1e-6 * trace(Ω̂)/P`` scales sensibly across datasets; the
    default ``1e-6`` is a raw floor that you should pair with a residual
    scaling step upstream.
    """
    S, P = residual_samples.shape
    if S < 2:
        raise ValueError(f"need ≥ 2 bootstrap samples, got {S}")
    centred = residual_samples - residual_samples.mean(axis=0, keepdims=True)
    omega = centred.T @ centred / (S - 1)
    return jnp.asarray(jnp.linalg.inv(omega + ridge * jnp.eye(P)))
