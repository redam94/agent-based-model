"""Profile SMM objective (T3.18).

For a single scalar parameter ``theta_i`` fixed on a grid of values, profile
the SMM objective by re-optimising the remaining parameters. A **flat
profile** (loss insensitive to ``theta_i`` over a wide range) is the
direct evidence of non-identifiability; profile curvature at the minimum
estimates the local standard error of ``theta_i``.

Implementation notes
--------------------
* Operates in **unconstrained flat space** so the inner optimiser reuses
  the same machinery as :func:`calibrate_smm`.
* Inner optimisation is short (default 50 Adam iters) and warm-started from
  the nominal ``theta_hat`` — full convergence per grid point is wasted
  budget when the outer profile is what we care about.
* ``parameter_index`` names a position in the flat unconstrained vector
  (see :func:`abm.calibration.identifiability.parameter_names`). This keeps
  the API tight: the caller chose to profile the j-th flat coordinate, the
  inner loop freezes that coordinate and lets the rest move.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxtyping import Array, Float

from abm.calibration.smm.loss import smm_loss_from_moments
from abm.calibration.smm.param_space import ParamSpace
from abm.kernel.types import Params

__all__ = ["ProfileConfig", "ProfileResult", "profile_smm"]

SimFn = Callable[[Params], Float[Array, "M"]]
WeightArr = Float[Array, "M"] | Float[Array, "M M"]


@dataclass(frozen=True)
class ProfileConfig:
    inner_max_iter: int = 50
    inner_lr: float = 5e-2
    """Lower default than the main optimizer — short bursts, warm starts."""


@dataclass(frozen=True)
class ProfileResult:
    parameter_index: int
    grid: Float[Array, "G"]
    """Grid of values for ``theta_i`` (in unconstrained space)."""
    loss: Float[Array, "G"]
    """Minimum of the SMM objective over the remaining parameters at each grid point."""
    flat_profile_flag: bool
    """True when the profile curvature over the grid is below ``flat_threshold``."""
    flat_threshold: float


def profile_smm(
    sim_fn: SimFn,
    m_obs_values: Float[Array, "M"],
    weight: WeightArr,
    space: ParamSpace,
    x_hat: Float[Array, "D"],
    parameter_index: int,
    *,
    grid: Float[Array, "G"] | None = None,
    grid_half_width: float = 2.0,
    grid_size: int = 11,
    config: ProfileConfig | None = None,
    flat_threshold: float = 0.01,
) -> ProfileResult:
    """Profile the SMM objective over ``theta[parameter_index]``.

    At each grid value, the target coordinate is held fixed and the
    remaining ``D - 1`` coordinates are optimised from the warm start
    ``x_hat``. Grid defaults to ``x_hat[i] +/- grid_half_width`` with
    ``grid_size`` points.

    ``flat_profile_flag`` is set when
    ``(loss.max() - loss.min()) / max(|loss.min()|, 1)`` is below
    ``flat_threshold`` — profile flatness as a fraction of loss scale.
    """
    if config is None:
        config = ProfileConfig()
    if grid is None:
        anchor = float(x_hat[parameter_index])
        grid = jnp.linspace(anchor - grid_half_width, anchor + grid_half_width, grid_size)

    mask = jnp.ones((space.dim,)).at[parameter_index].set(0.0)

    def loss_at_fixed(
        x: Float[Array, "D"], fixed_coord: Float[Array, ""]
    ) -> Float[Array, ""]:
        x_fixed = x.at[parameter_index].set(fixed_coord)
        params = space.from_unconstrained(x_fixed)
        m_sim = sim_fn(params)
        return smm_loss_from_moments(m_sim, m_obs_values, weight)

    grad_fn = jax.value_and_grad(loss_at_fixed, argnums=0)
    optimizer = optax.adam(config.inner_lr)

    @jax.jit
    def inner_step(
        x: Float[Array, "D"],
        state: optax.OptState,
        fixed_coord: Float[Array, ""],
    ) -> tuple[Float[Array, "D"], optax.OptState, Float[Array, ""]]:
        loss_val, grad = grad_fn(x, fixed_coord)
        # Zero gradient on the profiled coordinate so Adam never moves it.
        grad = grad * mask
        updates, new_state = optimizer.update(grad, state, x)
        x_new = optax.apply_updates(x, updates)
        # Enforce the fixed coordinate exactly (guards against float drift).
        x_new = x_new.at[parameter_index].set(fixed_coord)
        return x_new, new_state, loss_val

    losses: list[float] = []
    for gval in np.asarray(grid):
        x = x_hat.at[parameter_index].set(float(gval))
        state = optimizer.init(x)
        last = jnp.asarray(0.0)
        for _ in range(config.inner_max_iter):
            x, state, last = inner_step(x, state, jnp.asarray(float(gval)))
        losses.append(float(last))

    loss_arr = jnp.asarray(losses)
    lmin = float(loss_arr.min())
    lmax = float(loss_arr.max())
    flat = (lmax - lmin) / max(abs(lmin), 1.0) < flat_threshold
    return ProfileResult(
        parameter_index=parameter_index,
        grid=grid,
        loss=loss_arr,
        flat_profile_flag=bool(flat),
        flat_threshold=flat_threshold,
    )
