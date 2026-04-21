"""Moments: flat-vector view of observable quantities for SMM / HM / SBI.

Both the simulated kernel output and the observed target frames project into
the *same* ``Moments`` layout. The SMM loss compares them; the HM
implausibility compares them; the SBI summary statistics are read off them.
Keeping the projection in one place is what makes kernel/observation
decoupling work — the kernel doesn't know what a "moment" is, and the
loss / posterior machinery doesn't know what a kernel is.

Design
------
* ``Moments.values`` is ``Float[Array, "M"]`` — one flat vector so linear
  algebra (``J @ W @ J.T``, FIM, sloppy directions) is natural.
* ``Moments.block_spec`` carries ``(name, start, stop)`` triples as a static
  tuple so jit recompilations only trigger when the layout actually changes.
* The *names* of every scalar moment are also carried as a static tuple — one
  entry per position in ``values``. This is what the sensitivity-screen /
  sloppy-direction / equifinality-card artifacts render to humans.

Conventions
-----------
* Weekly latents live in ``[T, B, R]`` order in :class:`KernelOutput`; we
  flatten C-order so the outer axis is time and the inner-most is region.
  ``block_index(t, b, r, T, B, R)`` is ``t*B*R + b*R + r``.
* Brand / region / period indices in the *observed* projection must match
  the order in :class:`KernelConfig`; the target-frame projector is
  responsible for the mapping.
"""

from __future__ import annotations

from dataclasses import dataclass

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from abm.kernel.types import KernelConfig, KernelOutput

__all__ = [
    "DEFAULT_MOMENT_BLOCKS",
    "MomentSpec",
    "Moments",
    "project_kernel_output",
]

# Each entry maps a block name → the KernelOutput attribute it reads from.
# Keeping this as module-level data lets the SMM / HM layers treat unknown
# blocks as an error rather than silently dropping them.
_KERNEL_OUTPUT_ATTR: dict[str, str] = {
    "brand_sales": "brand_sales",
    "brand_share": "share",
    "funnel_awareness": "awareness_segment",
    "funnel_consideration": "consideration_segment",
    "funnel_purchase": "purchase_intent_segment",
}

# P3a default: weekly brand sales + share + funnel (A, C, P). Each block is
# shape (T, B, R). Advisor-suggested starting set — enough moments to identify
# the media-response block without swamping the SMM weight matrix.
DEFAULT_MOMENT_BLOCKS: tuple[str, ...] = (
    "brand_sales",
    "brand_share",
    "funnel_awareness",
    "funnel_consideration",
    "funnel_purchase",
)



@dataclass(frozen=True)
class MomentSpec:
    """Which observable blocks to include in the projection.

    ``blocks`` names from :data:`_KERNEL_OUTPUT_ATTR`. Order matters: it
    determines the layout of :class:`Moments.values` and the block slicing.
    """

    blocks: tuple[str, ...] = DEFAULT_MOMENT_BLOCKS

    def __post_init__(self) -> None:
        unknown = [b for b in self.blocks if b not in _KERNEL_OUTPUT_ATTR]
        if unknown:
            raise ValueError(
                f"Unknown moment blocks: {unknown}. "
                f"Known: {sorted(_KERNEL_OUTPUT_ATTR)}"
            )
        if len(set(self.blocks)) != len(self.blocks):
            raise ValueError(f"Duplicate moment blocks in spec: {self.blocks}")


class Moments(eqx.Module):
    """Flat vector of observable quantities with named block structure."""

    values: Float[Array, "M"]
    names: tuple[str, ...] = eqx.field(static=True)
    block_spec: tuple[tuple[str, int, int], ...] = eqx.field(static=True)

    @property
    def size(self) -> int:
        return len(self.names)

    def block(self, name: str) -> Float[Array, "..."]:
        """Slice out a named block as a flat 1-D view."""
        for n, start, stop in self.block_spec:
            if n == name:
                return self.values[start:stop]
        raise KeyError(f"No moment block named {name!r}")

    def block_names(self) -> tuple[str, ...]:
        return tuple(n for n, _, _ in self.block_spec)


def _block_names(block: str, cfg: KernelConfig) -> tuple[str, ...]:
    """Human-readable per-scalar names for a (T, B, R) block."""
    names: list[str] = []
    for t in range(cfg.horizon):
        for bn in cfg.brand_names:
            for rn in cfg.region_names:
                names.append(f"{block}[t={t},b={bn},r={rn}]")
    return tuple(names)


def project_kernel_output(
    output: KernelOutput,
    cfg: KernelConfig,
    spec: "MomentSpec | None" = None,
) -> Moments:
    """Project a kernel run into the flat moment vector layout.

    Every block is assumed (T, B, R) — the default kernel output shape for
    sales / share / funnel. Raises early if a configured block doesn't match.
    """
    if spec is None:
        spec = DEFAULT_SPEC
    parts: list[Float[Array, "..."]] = []
    names: list[str] = []
    block_spec: list[tuple[str, int, int]] = []
    offset = 0
    expected_shape = (cfg.horizon, cfg.n_brands, cfg.n_regions)
    for block in spec.blocks:
        attr = _KERNEL_OUTPUT_ATTR[block]
        arr = getattr(output, attr)
        if arr.shape != expected_shape:
            raise ValueError(
                f"Block {block!r} ({attr}) has shape {arr.shape}; "
                f"expected {expected_shape}"
            )
        flat = arr.reshape(-1)
        parts.append(flat)
        names.extend(_block_names(block, cfg))
        block_spec.append((block, offset, offset + flat.size))
        offset += flat.size
    values = jnp.concatenate(parts) if parts else jnp.zeros((0,))
    return Moments(
        values=values,
        names=tuple(names),
        block_spec=tuple(block_spec),
    )


# Bind the default-spec singleton after MomentSpec is defined.
DEFAULT_SPEC = MomentSpec()
