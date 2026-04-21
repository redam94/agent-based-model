"""Per-agent (A, C, P) state recurrence, driven by brand-level exposure.

Recurrences (for each agent ``n`` and brand ``b``; subscripts elided):

* **Awareness** -- exponential smoothing with soft fatigue saturation::

      A_t = alpha * A_{t-1} + (1 - alpha) * exposure_t / (1 + f * A_{t-1})

  where ``alpha = awareness_decay`` and ``f = fatigue_saturation``. The
  denominator implements fatigue: at high awareness, incremental exposure
  contributes less. The logistic form keeps the map smooth (differentiable
  for autodiff / HMC) and strictly positive, so no clipping is needed.

* **Consideration** -- convex combination of prior C and current A::

      C_t = g_c * A_t + (1 - g_c) * C_{t-1}

  where ``g_c = consideration_gain``. Convex combinations of bounded inputs
  stay bounded, so ``C in [0, 1]`` provided ``g_c in (0, 1)`` and ``A in [0, 1]``.

* **Purchase intent** -- same convex form driven by C::

      P_t = g_p * C_t + (1 - g_p) * P_{t-1}

  with ``g_p = purchase_gain``. Brand-level and region-level offsets on
  ``g_p`` (via hierarchical priors) are applied *before* entering this
  recurrence: :func:`run_state_recurrence` takes a per-(agent, brand)
  effective purchase gain so the caller wires up partial pooling.

All three states are per-agent-per-brand (``[N B]``). The scan carry is the
tuple ``(A, C, P)``; the scan input is per-period exposure ``[N B]``.
"""

from __future__ import annotations

import equinox as eqx
import jax
from jaxtyping import Array, Float

from .types import StateParams

# ---------------------------------------------------------------------------
# Single-step updates (kept public for reuse in tests / variants)
# ---------------------------------------------------------------------------


def update_awareness(
    a_prev: Float[Array, "N B"],
    exposure: Float[Array, "N B"],
    alpha: Float[Array, ""],
    fatigue: Float[Array, ""],
) -> Float[Array, "N B"]:
    """One awareness step. Keeps ``A`` in ``[0, 1]`` for well-formed inputs."""
    drive = exposure / (1.0 + fatigue * a_prev)
    return alpha * a_prev + (1.0 - alpha) * drive


def update_consideration(
    c_prev: Float[Array, "N B"],
    a_curr: Float[Array, "N B"],
    gain: Float[Array, ""],
) -> Float[Array, "N B"]:
    """Convex combination of prior C and current A."""
    return gain * a_curr + (1.0 - gain) * c_prev


def update_purchase_intent(
    p_prev: Float[Array, "N B"],
    c_curr: Float[Array, "N B"],
    gain: Float[Array, "N B"],
) -> Float[Array, "N B"]:
    """Convex combination of prior P and current C, with per-(agent, brand) gain.

    ``gain`` is ``[N B]`` so hierarchical offsets on ``purchase_gain``
    (brand-level, region-level) are baked in by the caller before the recurrence.
    """
    return gain * c_curr + (1.0 - gain) * p_prev


# ---------------------------------------------------------------------------
# Full recurrence over T
# ---------------------------------------------------------------------------


@eqx.filter_jit
def run_state_recurrence(
    exposure: Float[Array, "T N B"],
    a_init: Float[Array, "N B"],
    c_init: Float[Array, "N B"],
    p_init: Float[Array, "N B"],
    params: StateParams,
    purchase_gain_per_agent_brand: Float[Array, "N B"],
) -> tuple[
    Float[Array, "T N B"],
    Float[Array, "T N B"],
    Float[Array, "T N B"],
]:
    """Full (A, C, P) trajectories under the given exposure.

    The scan runs in time (the T axis); ``N`` and ``B`` are the broadcast
    axes inside each step. Autodiff reaches through the scan natively via
    :func:`jax.lax.scan`'s reverse-mode support.
    """

    alpha = params.awareness_decay
    f = params.fatigue_saturation
    gc = params.consideration_gain

    def step(
        carry: tuple[Float[Array, "N B"], Float[Array, "N B"], Float[Array, "N B"]],
        x_t: Float[Array, "N B"],
    ) -> tuple[
        tuple[Float[Array, "N B"], Float[Array, "N B"], Float[Array, "N B"]],
        tuple[Float[Array, "N B"], Float[Array, "N B"], Float[Array, "N B"]],
    ]:
        a_prev, c_prev, p_prev = carry
        a_t = update_awareness(a_prev, x_t, alpha, f)
        c_t = update_consideration(c_prev, a_t, gc)
        p_t = update_purchase_intent(p_prev, c_t, purchase_gain_per_agent_brand)
        return (a_t, c_t, p_t), (a_t, c_t, p_t)

    _, (a_traj, c_traj, p_traj) = jax.lax.scan(step, (a_init, c_init, p_init), exposure)
    return a_traj, c_traj, p_traj


__all__ = [
    "run_state_recurrence",
    "update_awareness",
    "update_consideration",
    "update_purchase_intent",
]
