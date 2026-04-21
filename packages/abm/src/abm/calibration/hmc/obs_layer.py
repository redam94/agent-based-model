"""BlackJAX NUTS on the observation layer (T3.28).

Given a structural parameter draw ``theta_struct`` from the SBI posterior,
the observation layer has its own parameters (noise scales, MIDAS weights,
etc.) that are differentiable *conditional* on ``theta_struct``. HMC on
this sub-posterior is exact (to within leapfrog numerical error) where
SBI is amortised + approximate, so we nest an HMC step inside the SBI
loop to clean up the observation-layer tail.

Scope
-----
This module provides a thin, tested wrapper around BlackJAX NUTS for any
user-supplied differentiable log-posterior ``log_p(obs_params)``. It is
not opinionated about what the observation-layer parameters are — the
caller provides the log-posterior and an initial position.

The design matches the tested compat probe from the session summary:
``blackjax.nuts(logdensity_fn, step_size, inverse_mass_matrix).init(x).step``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import blackjax
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

__all__ = ["HMCConfig", "HMCResult", "run_nuts"]

LogDensityFn = Callable[[Float[Array, "D"]], Float[Array, ""]]


@dataclass(frozen=True)
class HMCConfig:
    """NUTS hyperparameters + warmup policy."""

    n_warmup: int = 500
    n_samples: int = 1000
    step_size: float = 1e-2
    """Only used when ``adapt_step_size=False`` or as the starting point
    for window adaptation."""
    adapt_step_size: bool = True
    """Run BlackJAX's window adaptation during warmup; recommended."""
    target_acceptance: float = 0.8


@dataclass(frozen=True)
class HMCResult:
    samples: Float[Array, "S D"]
    acceptance_rate: float
    step_size: float
    """Final (adapted or fixed) step size."""
    n_warmup: int
    n_samples: int
    divergences: int


def run_nuts(
    log_density: LogDensityFn,
    initial_position: Float[Array, "D"],
    *,
    key: PRNGKeyArray,
    config: HMCConfig | None = None,
) -> HMCResult:
    """Run NUTS on ``log_density`` starting at ``initial_position``.

    Returns ``n_samples`` post-warmup samples plus acceptance and
    divergence counts. Divergences > 0 means the geometry has problems
    the sampler couldn't resolve; the caller should inspect them, not
    silently discard them.

    Implementation follows BlackJAX's standard recipe: ``window_adaptation``
    during warmup (when ``adapt_step_size=True``) to auto-tune step size
    and inverse mass matrix, then a plain ``nuts`` kernel for sampling.
    """
    if config is None:
        config = HMCConfig()

    key, warmup_key, sample_key = jax.random.split(key, 3)

    if config.adapt_step_size:
        warmup = blackjax.window_adaptation(
            blackjax.nuts,
            log_density,
            target_acceptance_rate=config.target_acceptance,
        )
        (state, parameters), _ = warmup.run(
            warmup_key, initial_position, num_steps=config.n_warmup
        )
        step_size_final = float(parameters["step_size"])
        nuts_kernel = blackjax.nuts(log_density, **parameters)
    else:
        dim = initial_position.shape[0]
        nuts_kernel = blackjax.nuts(
            log_density,
            step_size=config.step_size,
            inverse_mass_matrix=jnp.ones(dim),
        )
        state = nuts_kernel.init(initial_position)
        step_size_final = config.step_size

    @jax.jit
    def one_step(state: Any, rng_key: PRNGKeyArray) -> tuple[Any, Any]:
        state, info = nuts_kernel.step(rng_key, state)
        return state, (state.position, info)

    keys = jax.random.split(sample_key, config.n_samples)
    _, (positions, infos) = jax.lax.scan(one_step, state, keys)

    samples = jnp.asarray(positions)
    acc = float(jnp.mean(infos.acceptance_rate))
    divergences = int(jnp.sum(infos.is_divergent))

    return HMCResult(
        samples=samples,
        acceptance_rate=acc,
        step_size=step_size_final,
        n_warmup=config.n_warmup,
        n_samples=config.n_samples,
        divergences=divergences,
    )
