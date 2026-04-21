"""Hierarchical slicing of an SBI posterior (T3.27).

A single SNPE flow trained on the full flat unconstrained parameter vector
already captures the brand x region plate structure: the
:class:`HierarchicalParams` fields (brand_offset, region_offset, pool_sd)
are part of the flat vector, so the joint posterior includes them.

What's missing is a *view*: given posterior samples in flat space, slice
them into named pytree components so downstream reporting can surface
per-cell posteriors ("adstock for brand A on TV is 0.52 +/- 0.08") rather
than flat-vector indices. This module provides that slicing, powered by
:class:`ParamSpace`'s existing pytree-walk.

**Scope call.** Full hierarchical SBI -- a multilevel flow where the plate
structure is baked into the network architecture -- is a research topic,
not a session deliverable. The single-flow + structural-slice approach
delivers the practical "per-cell posterior" artifact the plan calls for,
while keeping T3.26's training a plain SNPE call.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from abm.calibration.smm.param_space import ParamSpace
from abm.kernel.types import Params

__all__ = ["HierarchicalPosteriorView", "slice_posterior_to_pytree"]


@dataclass(frozen=True)
class HierarchicalPosteriorView:
    """Posterior samples sliced into a batched ``Params`` pytree.

    ``params_samples`` is a ``Params`` where every leaf has an additional
    leading ``S`` axis (one per posterior sample), so reductions like
    ``.mean(axis=0)`` are straightforward.
    """

    params_samples: Params
    """Batched Params pytree: leading S axis on every leaf."""
    n_samples: int

    def mean(self) -> Params:
        """Per-leaf mean across posterior samples."""
        result: Params = jax.tree_util.tree_map(
            lambda x: jnp.mean(x, axis=0), self.params_samples
        )
        return result

    def std(self) -> Params:
        """Per-leaf std across posterior samples."""
        result: Params = jax.tree_util.tree_map(
            lambda x: jnp.std(x, axis=0), self.params_samples
        )
        return result


def slice_posterior_to_pytree(
    flat_samples: Float[Array, "S D"] | np.ndarray,
    space: ParamSpace,
) -> HierarchicalPosteriorView:
    """Map posterior samples from flat unconstrained space into batched ``Params``.

    Applies the natural-space bijection leaf-wise via
    :meth:`ParamSpace.from_unconstrained`, then stacks along a leading
    ``S`` axis. Brand- and region-indexed leaves (``adstock_decay [B K]``,
    ``purchase_gain_brand_offset [B]``) keep their plate shape, so the
    caller can index ``params_samples.media_response.adstock_decay[:, b, k]``
    to get the per-cell posterior.
    """
    flat = jnp.asarray(flat_samples)
    if flat.ndim != 2:
        raise ValueError(f"flat_samples must be (S, D), got {flat.shape}")
    if flat.shape[1] != space.dim:
        raise ValueError(
            f"flat_samples.shape[1] ({flat.shape[1]}) != space.dim ({space.dim})"
        )
    # Vectorise the bijection across the S axis.
    batched = jax.vmap(space.from_unconstrained)(flat)
    return HierarchicalPosteriorView(
        params_samples=batched, n_samples=int(flat.shape[0])
    )
