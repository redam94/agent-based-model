"""Parameter space transforms: natural ``Params`` <-> unconstrained flat vector.

Why this module exists
----------------------
The kernel requires physically meaningful parameter values:

* ``state.awareness_decay``      must be in ``[0, 1)`` (geometric persistence)
* ``media_response.adstock_decay`` must be in ``[0, 1)`` (geometric series)
* all ``*_gain`` / ``*_sd`` / ``hill_*`` fields must be strictly positive

Raw ``ravel_pytree`` + Adam would walk into these boundaries because the SMM
loss landscape goes flat outside feasible space. We wrap the flat vector in a
bijection — ``sigmoid`` for unit-interval leaves, ``softplus`` for positive
leaves, identity for real leaves — so the optimizer sees an unbounded
landscape and the kernel sees natural values.

A ``ParamSpace`` is instance-derived from a template ``Params`` so shape
dependencies on (B, K, R, M) are captured once at construction and frozen
into the JIT cache.

``params_leaves_flat(params, cfg)`` (below) is the companion helper for the
equifinality card — it returns a ``dict[str, Array]`` with named, un-flattened
leaves suitable for reporting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from abm.kernel.types import KernelConfig, Params

__all__ = ["ParamSpace", "params_leaves_flat"]

Kind = Literal["unit", "positive", "real"]


# Each tuple: (dotted path, transform kind). The path reflects the Params
# pytree structure and is used by _get / _replace. Order is canonical — it
# determines the flat-vector layout.
_LEAF_SPEC: tuple[tuple[str, Kind], ...] = (
    ("state.awareness_decay", "unit"),
    ("state.consideration_gain", "positive"),
    ("state.purchase_gain", "positive"),
    ("state.fatigue_saturation", "positive"),
    ("choice.mnl_scale", "positive"),
    ("choice.outside_option_intercept", "real"),
    ("media_response.adstock_decay", "unit"),
    ("media_response.hill_shape", "positive"),
    ("media_response.hill_half_sat", "positive"),
    ("hierarchical.purchase_gain_brand_offset", "real"),
    ("hierarchical.purchase_gain_region_offset", "real"),
    ("hierarchical.purchase_gain_brand_pool_sd", "positive"),
    ("hierarchical.purchase_gain_region_pool_sd", "positive"),
    ("macro_kappa", "real"),
)


def _get(params: Params, path: str) -> Float[Array, "..."]:
    val: object = params
    for part in path.split("."):
        val = getattr(val, part)
    return jnp.asarray(val)


def _replace(params: Params, path: str, new_val: Float[Array, "..."]) -> Params:
    """Return a copy of ``params`` with ``path`` replaced by ``new_val``."""
    parts = path.split(".")
    if len(parts) == 1:
        return eqx.tree_at(  # type: ignore[no-any-return]
            lambda p: getattr(p, parts[0]), params, replace=new_val
        )
    outer_name, inner = parts[0], ".".join(parts[1:])
    outer = getattr(params, outer_name)
    new_outer = _replace(outer, inner, new_val)
    return eqx.tree_at(  # type: ignore[no-any-return]
        lambda p: getattr(p, outer_name), params, replace=new_outer
    )


# ---------------------------------------------------------------------------
# Bijections
# ---------------------------------------------------------------------------
# float32 sigmoid saturates exactly at 0 and 1 for |x| ≳ 17, which breaks the
# kernel's geometric adstock (division by 1 - decay). We clamp the natural-
# space range into (eps, 1-eps) and (eps, inf) so large optimiser steps still
# map to strictly feasible params. The eps is small enough that calibration
# accuracy is not materially affected.

_UNIT_EPS = 1e-4
_POS_EPS = 1e-4


def _natural_to_real(x: Float[Array, "..."], kind: Kind) -> Float[Array, "..."]:
    if kind == "unit":
        # Undo the affine clamp: y = (x - eps) / (1 - 2 eps), then logit.
        y = jnp.clip((x - _UNIT_EPS) / (1.0 - 2.0 * _UNIT_EPS), 1e-6, 1.0 - 1e-6)
        return jnp.log(y) - jnp.log1p(-y)
    if kind == "positive":
        # Undo the additive floor: y = x - eps, then inverse softplus.
        y = jnp.clip(x - _POS_EPS, 1e-9, None)
        return jnp.log(jnp.expm1(y))
    return x


def _real_to_natural(x: Float[Array, "..."], kind: Kind) -> Float[Array, "..."]:
    if kind == "unit":
        return _UNIT_EPS + (1.0 - 2.0 * _UNIT_EPS) * jax.nn.sigmoid(x)
    if kind == "positive":
        return _POS_EPS + jax.nn.softplus(x)
    return x


# ---------------------------------------------------------------------------
# ParamSpace
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParamSpace:
    """Mapping between ``Params`` pytree and an unconstrained flat vector.

    Construct once per calibration (the template captures shapes); reuse
    across optimizer steps. ``dim`` is the flat-vector dimension.
    """

    template: Params
    _shapes: tuple[tuple[int, ...], ...]
    _sizes: tuple[int, ...]
    _offsets: tuple[int, ...]
    _dim: int

    @staticmethod
    def from_template(template: Params) -> "ParamSpace":
        shapes = tuple(tuple(_get(template, p).shape) for p, _ in _LEAF_SPEC)
        sizes = tuple(int(np.prod(s)) if s else 1 for s in shapes)
        offsets = tuple(int(o) for o in np.cumsum((0, *sizes)))
        return ParamSpace(
            template=template,
            _shapes=shapes,
            _sizes=sizes,
            _offsets=offsets,
            _dim=int(offsets[-1]),
        )

    @property
    def dim(self) -> int:
        return self._dim

    def to_unconstrained(self, params: Params) -> Float[Array, "D"]:
        parts: list[Float[Array, "..."]] = []
        for path, kind in _LEAF_SPEC:
            val = _get(params, path)
            u = _natural_to_real(jnp.reshape(val, (-1,)), kind)
            parts.append(u)
        return jnp.concatenate(parts)

    def from_unconstrained(self, x: Float[Array, "D"]) -> Params:
        out = self.template
        for (path, kind), shape, start, stop in zip(
            _LEAF_SPEC,
            self._shapes,
            self._offsets[:-1],
            self._offsets[1:],
            strict=True,
        ):
            natural = _real_to_natural(x[start:stop].reshape(shape), kind)
            out = _replace(out, path, natural)
        return out


# ---------------------------------------------------------------------------
# Named-leaf helper for the equifinality card
# ---------------------------------------------------------------------------


def params_leaves_flat(params: Params, cfg: KernelConfig) -> dict[str, Array]:
    """Return named, un-flattened leaves as ``{name: array}``.

    Used by the equifinality card for human-readable cluster summaries
    (``"media_response.adstock_decay[b0, tv] = 0.52 +- 0.08"``). Callers
    format the index labels using ``cfg.brand_names`` / ``cfg.channel_names``.
    """
    del cfg  # names are carried via leaf shapes; caller maps indices using cfg.
    out: dict[str, Array] = {}
    for path, _ in _LEAF_SPEC:
        out[path] = _get(params, path)
    return out
