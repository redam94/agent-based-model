"""K-seed CRN averaging for the SMM sim function.

The kernel is stochastic — different PRNG seeds produce different moment
vectors for the same ``Params``. SMM (and the Jacobian / FIM diagnostics
that come next) compare simulated moments to observed ones; without
averaging, the single-seed noise appears as loss curvature the optimiser
fights against.

Averaging *with CRN held fixed* is the standard variance-reduction trick:
the same K root keys are reused across every θ evaluation, so the *only*
source of variation across calls is the parameter change. This reduces
the Monte Carlo noise from O(1/sqrt(1)) to O(1/sqrt(K)) while keeping the
objective deterministic in θ (autodiff-friendly).

Usage
-----
    from abm.kernel.kernel import run_kernel
    from abm.observation import project_kernel_output

    def sim_one(params, key):
        out = run_kernel(cfg, inputs, params, key)
        return project_kernel_output(out, cfg).values

    keys = jax.random.split(jax.random.key(0), K)
    avg_sim = k_seed_averaged_sim(sim_one, keys)
    m_sim = avg_sim(params)                       # mean over K seeds
    m_sim, m_std = k_seed_mean_and_std(sim_one, keys)(params)  # with variance
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from abm.kernel.types import Params

__all__ = ["k_seed_averaged_sim", "k_seed_mean_and_std"]

SimSingleKey = Callable[[Params, PRNGKeyArray], Float[Array, "M"]]


def k_seed_averaged_sim(
    sim_one: SimSingleKey,
    keys: PRNGKeyArray,
) -> Callable[[Params], Float[Array, "M"]]:
    """Return ``p -> mean_k sim_one(p, keys[k])``.

    The returned function is differentiable in ``params`` and JIT-friendly;
    the ``keys`` array is closed over, so CRN is genuinely common across
    calls. Use a distinct ``keys`` array if you want to re-randomise.
    """

    def averaged(params: Params) -> Float[Array, "M"]:
        per_seed = jax.vmap(sim_one, in_axes=(None, 0))(params, keys)
        return jnp.asarray(per_seed.mean(axis=0))

    return averaged


def k_seed_mean_and_std(
    sim_one: SimSingleKey,
    keys: PRNGKeyArray,
) -> Callable[[Params], tuple[Float[Array, "M"], Float[Array, "M"]]]:
    """Mean + per-moment std under CRN-held-fixed.

    The std is useful for (a) deciding an appropriate ``K`` (stop scaling
    when std is small relative to residuals) and (b) the moment-sensitivity
    screen in T3.14.
    """

    def mean_std(
        params: Params,
    ) -> tuple[Float[Array, "M"], Float[Array, "M"]]:
        per_seed = jax.vmap(sim_one, in_axes=(None, 0))(params, keys)
        return (
            jnp.asarray(per_seed.mean(axis=0)),
            jnp.asarray(per_seed.std(axis=0)),
        )

    return mean_std
