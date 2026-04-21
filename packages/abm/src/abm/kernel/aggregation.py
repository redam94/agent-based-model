"""Aggregate per-agent state and choice outputs into segment-level tensors.

The kernel carries per-agent state and choice probabilities inside the scan;
the observation layer and ``KernelOutput`` contract are segment-level
(``[T B R]``). This module does the rollup.

Partitioning is by ``agent_region_idx`` (which region each agent belongs to).
Per-segment means use :func:`jax.ops.segment_sum` / scatter-add and divide by
segment counts. Sales use ``sum_{agent in region} choice_prob`` directly.

Everything is JIT-friendly; the segment id tensor is dynamic so the scatter
works inside a traced function.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int


def _segment_mean(
    values: Float[Array, "T N B"],
    segment_ids: Int[Array, "N"],
    num_segments: int,
) -> Float[Array, "T R B"]:
    """Mean per region of a ``[T N B]`` tensor.

    Scatters values into ``[T, R, B]`` and divides by the number of agents
    assigned to each region (shape-preserving: empty regions get 0/0 -> 0).
    """
    def scatter_one(x_tnb: Float[Array, "N B"]) -> Float[Array, "R B"]:
        return jax.ops.segment_sum(x_tnb, segment_ids, num_segments=num_segments)

    sums = jax.vmap(scatter_one)(values)  # [T R B]

    counts = jax.ops.segment_sum(
        jnp.ones_like(segment_ids, dtype=values.dtype), segment_ids, num_segments=num_segments
    )  # [R]
    counts = jnp.maximum(counts, 1.0)     # avoid 0/0 for empty regions
    return sums / counts[None, :, None]


@eqx.filter_jit
def aggregate_state_to_segment(
    a_traj: Float[Array, "T N B"],
    c_traj: Float[Array, "T N B"],
    p_traj: Float[Array, "T N B"],
    agent_region_idx: Int[Array, "N"],
    n_regions: int,
) -> tuple[
    Float[Array, "T R B"],
    Float[Array, "T R B"],
    Float[Array, "T R B"],
]:
    """Segment-level (region-level) means of A, C, P trajectories.

    ``num_segments`` is passed as a Python int (static) so the scatter shape
    is known at trace time. ``R`` here equals ``n_regions`` (degenerate =1 is
    fine, shape-stable).
    """
    a_seg = _segment_mean(a_traj, agent_region_idx, n_regions)
    c_seg = _segment_mean(c_traj, agent_region_idx, n_regions)
    p_seg = _segment_mean(p_traj, agent_region_idx, n_regions)
    # [T R B] -> [T B R] to match KernelOutput convention
    return (
        jnp.swapaxes(a_seg, 1, 2),
        jnp.swapaxes(c_seg, 1, 2),
        jnp.swapaxes(p_seg, 1, 2),
    )


@eqx.filter_jit
def aggregate_brand_sales_and_share(
    brand_prob: Float[Array, "T N B"],
    agent_region_idx: Int[Array, "N"],
    n_regions: int,
) -> tuple[Float[Array, "T B R"], Float[Array, "T B R"]]:
    """Sum choice probabilities across agents per region -> brand sales + share.

    Sales (expected count) = ``sum_{n in region r} prob[t, n, b]``.
    Share = sales / (sum over brands within region). Outside option is
    implicitly absorbed -- the share along B does not sum to 1 when there's a
    non-trivial outside probability, which is the intended observation
    quantity.
    """
    def scatter_one(x: Float[Array, "N B"]) -> Float[Array, "R B"]:
        return jax.ops.segment_sum(x, agent_region_idx, num_segments=n_regions)

    sales_trb = jax.vmap(scatter_one)(brand_prob)      # [T R B]
    sales_tbr = jnp.swapaxes(sales_trb, 1, 2)          # [T B R]

    # Share = sales / region population. Region population = sum over brands + outside,
    # but we only have brand probs here. Use region agent count as the denominator,
    # which turns per-period expected share into fraction-of-region-population.
    counts = jax.ops.segment_sum(
        jnp.ones_like(agent_region_idx, dtype=brand_prob.dtype),
        agent_region_idx,
        num_segments=n_regions,
    )                                                  # [R]
    counts = jnp.maximum(counts, 1.0)
    share_tbr = sales_tbr / counts[None, None, :]
    return sales_tbr, share_tbr


__all__ = [
    "aggregate_brand_sales_and_share",
    "aggregate_state_to_segment",
]
