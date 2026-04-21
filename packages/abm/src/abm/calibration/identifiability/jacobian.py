"""Analytic moment Jacobian via ``jax.jacfwd``.

The Jacobian ``J[m, d] = d m_sim[m] / d x[d]`` is the central object for
every identifiability diagnostic — rank, condition, FIM, sloppy directions,
moment sensitivity. Computed in the **unconstrained flat parameter space**
(the space the optimiser sees) so all downstream reports reflect what the
optimiser can actually explore.

Autodiff rationale
------------------
``jax.jacfwd`` is cheaper than ``jax.jacrev`` when ``D < M`` (fewer
parameters than moments) — our case, since a moderately sized calibration
has ~30 unconstrained parameters and hundreds of moments. ``jacfwd`` runs
one forward pass per parameter dimension; ``jacrev`` runs one backward pass
per moment. For the reverse case (tiny summary-stat setups), set
``mode='rev'``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from abm.calibration.smm.param_space import ParamSpace
from abm.kernel.types import Params

__all__ = ["moment_jacobian"]

SimFn = Callable[[Params], Float[Array, "M"]]


def moment_jacobian(
    sim_fn: SimFn,
    space: ParamSpace,
    x: Float[Array, "D"],
    *,
    mode: Literal["fwd", "rev"] = "fwd",
) -> Float[Array, "M D"]:
    """Return ``J[m, d] = d m_sim[m] / d x[d]`` at unconstrained point ``x``.

    Finite-difference cross-check
    -----------------------------
    Not baked in at runtime, but trivial to verify in tests::

        J_ad = moment_jacobian(sim_fn, space, x)
        J_fd = _finite_diff(lambda y: sim_fn(space.from_unconstrained(y)), x)
        np.testing.assert_allclose(J_ad, J_fd, rtol=1e-4)
    """

    def f(y: Float[Array, "D"]) -> Float[Array, "M"]:
        return sim_fn(space.from_unconstrained(y))

    if mode == "fwd":
        return jnp.asarray(jax.jacfwd(f)(x))
    return jnp.asarray(jax.jacrev(f)(x))
