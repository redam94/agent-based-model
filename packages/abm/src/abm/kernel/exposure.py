"""Media exposure: adstock (carryover) + Hill (saturation) + per-agent contraction.

The three stages are kept separate and pure so each can be:

* autodiffed independently (``jax.jacfwd`` on :func:`apply_hill` gives the
  direct media-response derivatives used by the FIM in T3.19);
* ``jit``-compiled without per-run recompilation (all shapes come from the
  static :class:`KernelConfig`);
* unit-tested in isolation (property tests in T1.15 verify monotonicity).

Nothing here is stateful across periods *except* adstock, which is a
first-order geometric recurrence implemented via :func:`jax.lax.scan`.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

# ---------------------------------------------------------------------------
# Stage 1: Adstock (carryover)
# ---------------------------------------------------------------------------


@eqx.filter_jit
def apply_adstock(
    spend: Float[Array, "T B R K"],
    decay: Float[Array, "B K"],
) -> Float[Array, "T B R K"]:
    """Geometric adstock over the time axis.

    For each (brand, region, channel), the adstocked series is::

        a_t = spend_t + decay_{b,k} * a_{t-1},    a_{-1} = 0

    Implemented with :func:`jax.lax.scan` so the compile cost is ``O(T)`` at
    most, not ``O(T)`` traced ops. ``decay`` is broadcast across regions —
    adstock decay is a property of the (brand, channel) pair, not the region.
    """
    # Broadcast [B K] -> [B R K] with a length-1 axis so pointwise works.
    B, K = decay.shape
    R = spend.shape[2]
    decay_brk = jnp.broadcast_to(decay[:, None, :], (B, R, K))

    def step(
        carry: Float[Array, "B R K"], x: Float[Array, "B R K"]
    ) -> tuple[Float[Array, "B R K"], Float[Array, "B R K"]]:
        a = x + decay_brk * carry
        return a, a

    init = jnp.zeros_like(spend[0])
    _, out = jax.lax.scan(step, init, spend)
    return out


# ---------------------------------------------------------------------------
# Stage 2: Hill (saturation)
# ---------------------------------------------------------------------------


@eqx.filter_jit
def apply_hill(
    adstocked: Float[Array, "T B R K"],
    shape: Float[Array, "B K"],
    half_sat: Float[Array, "B K"],
) -> Float[Array, "T B R K"]:
    """Hill / Michaelis-Menten saturation on adstocked exposure.

    ``effective = x^kappa / (x^kappa + half_sat^kappa)``, where ``kappa`` is
    the Hill shape parameter. Output is bounded in ``[0, 1)``.

    Numerically safe at ``x = 0`` — ``x^kappa`` goes to ``0`` and the
    denominator is ``half_sat^kappa > 0``.
    """
    kappa = shape[None, :, None, :]        # [1 B 1 K]
    half = half_sat[None, :, None, :]      # [1 B 1 K]
    # Clamp to avoid 0^kappa blowing up gradients at exactly zero.
    x = jnp.maximum(adstocked, 0.0)
    xk = jnp.power(x + 1e-12, kappa)
    hk = jnp.power(half + 1e-12, kappa)
    return xk / (xk + hk)


# ---------------------------------------------------------------------------
# Stage 3: Per-agent exposure contraction
# ---------------------------------------------------------------------------


@eqx.filter_jit
def per_agent_exposure(
    effective: Float[Array, "T B R K"],
    agent_channel_prefs: Float[Array, "N K"],
    agent_region_idx: Int[Array, "N"],
) -> Float[Array, "T N B"]:
    """Project channel-level effective exposure into per-agent brand exposure.

    For agent ``n`` in region ``r(n)``::

        exposure[t, n, b] = sum_k  channel_prefs[n, k] * effective[t, b, r(n), k]

    The region lookup is a ``gather`` over the ``R`` axis, which JAX compiles
    to a contiguous scatter-gather on CPU and a reshape on TPU.

    Shape budget: for T=52, B=10, R=50, K=8, N=50_000 this is about
    20 MB of fp32 -- fine to materialise.
    """
    # Gather effective exposure for each agent's region -> [T N B K]
    effective_at_agent = effective[:, :, agent_region_idx, :]          # [T B N K]
    effective_at_agent = jnp.swapaxes(effective_at_agent, 1, 2)        # [T N B K]
    # Contract over channels with per-agent channel preferences.
    # einsum: [T N B K], [N K] -> [T N B]
    return jnp.einsum("tnbk,nk->tnb", effective_at_agent, agent_channel_prefs)


# ---------------------------------------------------------------------------
# Convenience: full exposure pipeline
# ---------------------------------------------------------------------------


@eqx.filter_jit
def compute_exposure(
    spend: Float[Array, "T B R K"],
    decay: Float[Array, "B K"],
    shape: Float[Array, "B K"],
    half_sat: Float[Array, "B K"],
    agent_channel_prefs: Float[Array, "N K"],
    agent_region_idx: Int[Array, "N"],
) -> tuple[Float[Array, "T B R K"], Float[Array, "T N B"]]:
    """One-call pipeline: spend -> adstocked -> effective -> per-agent.

    Returns both the ``[T B R K]`` effective exposure (for diagnostics and
    observation moments) and the ``[T N B]`` per-agent brand exposure (input
    to the state recurrence in T1.7).
    """
    adstocked = apply_adstock(spend, decay)
    effective = apply_hill(adstocked, shape, half_sat)
    agent_exposure = per_agent_exposure(effective, agent_channel_prefs, agent_region_idx)
    return effective, agent_exposure


__all__ = [
    "apply_adstock",
    "apply_hill",
    "compute_exposure",
    "per_agent_exposure",
]
