"""SMM loss on a pair of aligned moment vectors.

Design (per advisor review):

* **Moments-first.** The core loss ``smm_loss_from_moments`` is scalar and
  scalar-valued; it takes flat arrays only. Composition with the kernel
  (``sim_fn(θ) → m_sim``), with CRN averaging (T3.12), and with the Jacobian
  machinery (T3.13) happens *outside* the loss, which keeps each piece
  independently jittable and testable.
* **Masking is done once, outside the loss.** Observed cells are subset to
  the *present* indices by :func:`present_index` at calibration setup. The
  loss only ever sees fully-present residuals. This avoids the Schur-complement
  trap where ``W * mask[:,None] * mask[None,:]`` is ≠ the efficient weight on
  the observed subset.
* **Diagonal vs full W** is branched on ``W.ndim`` at trace time — JIT
  specialises on rank so both paths are fully fused.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int

__all__ = [
    "huber_rho",
    "present_index",
    "residual_on_presence",
    "smm_loss_from_moments",
    "smm_loss_huber",
]


def present_index(presence: np.ndarray | Bool[Array, "M"]) -> np.ndarray:
    """Integer indices of present cells. Runs in numpy — output shape depends
    on data, so we materialise it once at calibration setup. Downstream code
    does ``m_sim.values[idx]`` / ``m_obs.values[idx]`` inside JIT with static
    shapes.
    """
    return np.flatnonzero(np.asarray(presence))


def residual_on_presence(
    m_sim_values: Float[Array, "M"],
    m_obs_values: Float[Array, "M"],
    idx: Int[Array, "P"] | np.ndarray,
) -> Float[Array, "P"]:
    """Gather the residual at present cells. Observed NaNs (from absent rows)
    never appear here because ``idx`` only names present positions."""
    return m_sim_values[idx] - m_obs_values[idx]


def smm_loss_from_moments(
    m_sim_values: Float[Array, "P"],
    m_obs_values: Float[Array, "P"],
    weight: Float[Array, "P"] | Float[Array, "P P"],
) -> Float[Array, ""]:
    """Quadratic SMM loss ``r^T W r`` on already-subsetted present cells.

    Both diagonal (``weight.ndim == 1``) and full (``weight.ndim == 2``) weight
    matrices are supported; the branch is resolved at trace time.
    """
    r = m_sim_values - m_obs_values
    if weight.ndim == 1:
        return jnp.sum(weight * r * r)
    if weight.ndim == 2:
        return r @ (weight @ r)
    raise ValueError(f"weight must have ndim 1 or 2, got {weight.ndim}")


def huber_rho(
    u: Float[Array, "..."], *, delta: float = 1.0
) -> Float[Array, "..."]:
    """Huber rho: quadratic for ``|u| <= delta``, linear with matching slope
    beyond. The linear tail reduces the influence of individual residuals
    more than ``delta`` standard deviations from the fit; classical robust
    statistic for outlier-contaminated data."""
    abs_u = jnp.abs(u)
    quad = 0.5 * u * u
    lin = delta * (abs_u - 0.5 * delta)
    return jnp.where(abs_u <= delta, quad, lin)


def smm_loss_huber(
    m_sim_values: Float[Array, "P"],
    m_obs_values: Float[Array, "P"],
    weight: Float[Array, "P"],
    *,
    delta: float = 1.0,
) -> Float[Array, ""]:
    """Huber-robust SMM loss on a **diagonal** weight.

    Residuals are pre-scaled by ``sqrt(weight)`` so ``delta`` has a uniform
    meaning ("delta standard deviations"). Full-weight-matrix Huber is not
    well-defined as a plain quadratic form — use the diagonal variant.
    """
    scaled = jnp.sqrt(weight) * (m_sim_values - m_obs_values)
    return jnp.sum(huber_rho(scaled, delta=delta))
