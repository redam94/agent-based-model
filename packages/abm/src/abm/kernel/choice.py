"""Multinomial logit (MNL) brand choice, per agent per period.

Utility of brand ``b`` for agent ``n`` at period ``t``::

    u_{tnb} = tau * P_{tnb} + log(brand_affinity_{nb} + eps) - price_sensitivity_n * log(price_{tbr(n)})

and the outside option has utility ``u_0 = outside_option_intercept`` (scalar).
``tau = mnl_scale`` temperature controls how deterministic choice is: larger
``tau`` means choice concentrates on the top-utility brand.

Choice probabilities are ``softmax`` over ``(u_0, u_1, ..., u_B)``. The
function returns the ``[T N (B+1)]`` probability tensor (outside option in
slot 0 would be standard, but we put it in the last slot so brand indices
line up with ``bundle.brands.names``).

**Shape conventions** (consistent with exposure / state):

* ``purchase_intent``: ``[T N B]``
* ``brand_affinity``:  ``[N B]``     -- time-invariant per agent
* ``price``:           ``[T B R]``    -- gathered per agent below
* ``agent_region_idx``: ``[N]``
* returns ``brand_prob: [T N B]`` and ``outside_prob: [T N]``. They sum to 1
  along the last axis (after concatenating outside) by construction.

All autodiff-clean: ``jax.grad`` reaches through to ``tau``, ``mnl_scale``,
brand_affinity, etc.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from .types import ChoiceParams

_EPS = 1e-8


@eqx.filter_jit
def compute_choice_probabilities(
    purchase_intent: Float[Array, "T N B"],
    brand_affinity: Float[Array, "N B"],
    price: Float[Array, "T B R"],
    agent_region_idx: Int[Array, "N"],
    price_sensitivity: Float[Array, "N"],
    params: ChoiceParams,
) -> tuple[Float[Array, "T N B"], Float[Array, "T N"]]:
    """MNL choice probabilities; returns ``(brand_prob, outside_prob)``.

    ``brand_prob.sum(axis=-1) + outside_prob == 1`` elementwise (within fp32
    rounding) by softmax construction.
    """
    tau = params.mnl_scale
    # Gather per-agent price: [T B R] -> [T N B] by taking region r(n) for each agent.
    # price[t, b, r(n)] -> axis order: [T, B, N] then transpose to [T, N, B].
    price_tbn = price[:, :, agent_region_idx]             # [T B N]
    price_tnb = jnp.swapaxes(price_tbn, 1, 2)             # [T N B]
    log_price = jnp.log(price_tnb + _EPS)

    # Log-affinity broadcast over T.
    log_aff = jnp.log(brand_affinity + _EPS)[None, :, :]   # [1 N B]

    # Price sensitivity is per-agent; broadcast over T and B.
    ps = price_sensitivity[None, :, None]                  # [1 N 1]

    brand_util = tau * purchase_intent + log_aff - ps * log_price       # [T N B]
    outside_util = params.outside_option_intercept                      # scalar

    # Softmax over B + outside. Assemble [T N B+1], softmax, split back.
    T, N, B = brand_util.shape
    outside_plane = jnp.broadcast_to(outside_util, (T, N, 1))
    all_util = jnp.concatenate([brand_util, outside_plane], axis=-1)    # [T N B+1]
    # Numerically stable softmax.
    m = jnp.max(all_util, axis=-1, keepdims=True)
    ex = jnp.exp(all_util - m)
    probs = ex / jnp.sum(ex, axis=-1, keepdims=True)                    # [T N B+1]
    brand_prob = probs[..., :B]
    outside_prob = probs[..., B]
    return brand_prob, outside_prob


__all__ = ["compute_choice_probabilities"]
