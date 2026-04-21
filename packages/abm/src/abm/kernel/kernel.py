"""Kernel entry point: compose exposure, state, choice, aggregation.

The kernel is a pure function of ``(cfg, inputs, params, key)`` that returns
a :class:`KernelOutput`. Everything autodiffs end-to-end, compiles under
``jax.jit`` on first call (then reused for identical shapes), and supports
``vmap`` over the PRNG key axis for CRN-parallel multi-seed runs.

Hierarchical offsets on ``purchase_gain`` are applied here (outside the
per-step recurrence) so the state module stays narrowly focused.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from .aggregation import aggregate_brand_sales_and_share, aggregate_state_to_segment
from .choice import compute_choice_probabilities
from .exposure import compute_exposure
from .state import run_state_recurrence
from .types import KernelConfig, KernelInputs, KernelOutput, Params


def _effective_purchase_gain(
    base: Float[Array, ""],
    brand_offset: Float[Array, "B"],
    region_offset: Float[Array, "R"],
    agent_region_idx: Array,
) -> Float[Array, "N B"]:
    """Per-agent-per-brand purchase gain with hierarchical offsets.

    Parameterised on the logit scale so pool SDs in priors stay
    well-behaved; the final gain is ``sigmoid(logit(base) + brand_b + region_{r(n)})``.
    """
    # logit(base), clipped away from 0/1 to avoid ±inf.
    b = jnp.clip(base, 1e-4, 1.0 - 1e-4)
    logit_base = jnp.log(b / (1.0 - b))
    # agent_region_idx: [N], region_offset: [R] -> [N]
    region_per_agent = region_offset[agent_region_idx]            # [N]
    # combine [N 1] + [1 B] + [N 1]
    logit = logit_base + brand_offset[None, :] + region_per_agent[:, None]
    return 1.0 / (1.0 + jnp.exp(-logit))


@eqx.filter_jit
def run_kernel(
    cfg: KernelConfig,
    inputs: KernelInputs,
    params: Params,
    key: PRNGKeyArray,
) -> KernelOutput:
    """End-to-end kernel: spend -> exposure -> state -> choice -> segment rollup.

    Stochastic choice sampling lands in a later task (T1.11); for P1 the
    choice output is the expected brand probability, which is deterministic
    and sufficient for SMM / HM / SBI calibration since they consume moments.
    """
    # --- Stage 1: exposure pipeline (adstock + Hill + per-agent contraction)
    effective_adstocked, agent_exposure = compute_exposure(
        inputs.media_spend,
        params.media_response.adstock_decay,
        params.media_response.hill_shape,
        params.media_response.hill_half_sat,
        inputs.agent_channel_prefs,
        inputs.agent_region_idx,
    )

    # --- Stage 2: hierarchical purchase gain (N, B) with brand + region offsets
    pg_nb = _effective_purchase_gain(
        params.state.purchase_gain,
        params.hierarchical.purchase_gain_brand_offset,
        params.hierarchical.purchase_gain_region_offset,
        inputs.agent_region_idx,
    )

    # --- Stage 3: state recurrence (A, C, P)
    a_init = inputs.agent_brand_affinity       # seed awareness from prior affinity
    c_init = jnp.zeros_like(a_init)
    p_init = jnp.zeros_like(a_init)
    a_traj, c_traj, p_traj = run_state_recurrence(
        agent_exposure, a_init, c_init, p_init, params.state, pg_nb
    )

    # --- Stage 4: choice (MNL over brands + outside option)
    # Price sensitivity is per-agent; for P1 default it to zero (data loader
    # will supply this once T1.2 AgentPriceSensitivity is wired; kernel is
    # a pure function and simply consumes whatever's provided). Use a
    # constant vector of length N.
    price_sensitivity = jnp.zeros((cfg.n_agents,), dtype=inputs.pricing.dtype)

    brand_prob, outside_prob = compute_choice_probabilities(
        p_traj,
        inputs.agent_brand_affinity,
        inputs.pricing,
        inputs.agent_region_idx,
        price_sensitivity,
        params.choice,
    )
    _ = outside_prob  # reserved for future outside-share reporting

    # --- Stage 5: aggregate to segment (T B R) outputs
    brand_sales, share = aggregate_brand_sales_and_share(
        brand_prob, inputs.agent_region_idx, cfg.n_regions
    )
    a_seg, c_seg, p_seg = aggregate_state_to_segment(
        a_traj, c_traj, p_traj, inputs.agent_region_idx, cfg.n_regions
    )

    return KernelOutput(
        brand_sales=brand_sales,
        share=share,
        awareness_segment=a_seg,
        consideration_segment=c_seg,
        purchase_intent_segment=p_seg,
        exposure_adstocked=effective_adstocked,
    )


__all__ = ["run_kernel"]
