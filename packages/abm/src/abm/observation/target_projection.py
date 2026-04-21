"""Project observed target frames into the :class:`Moments` layout.

The simulated side (``project_kernel_output``) and the observed side (here)
must produce vectors of the same length, in the same block order, with the
same (period, brand, region) ordering. That alignment is what makes the SMM
loss ``(m_obs - m_sim)^T W (m_obs - m_sim)`` well-defined.

Missing cells are filled with NaN in the values vector and False in the
presence mask so downstream loss code can mask them out explicitly.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jaxtyping import Array, Bool, Float

from abm.kernel.types import KernelConfig
from abm.observation.moments import (
    _KERNEL_OUTPUT_ATTR,
    DEFAULT_SPEC,
    Moments,
    MomentSpec,
    _block_names,
)

__all__ = ["ProjectedTargets", "project_target_frames"]


# Which source frame and value column feed each moment block, plus any
# state_var filter for the funnel blocks.
_TARGET_MAP: dict[str, tuple[str, str, str | None]] = {
    "brand_sales": ("sales", "sales", None),
    "brand_share": ("share", "share", None),
    "funnel_awareness": ("funnel", "value", "awareness"),
    "funnel_consideration": ("funnel", "value", "consideration"),
    "funnel_purchase": ("funnel", "value", "purchase_intent"),
}


class ProjectedTargets(eqx.Module):
    """Observed moments + presence mask aligned to a :class:`MomentSpec`."""

    moments: Moments
    presence: Bool[Array, "M"]

    @property
    def size(self) -> int:
        return int(self.presence.size)


def _pivot_tbr(
    df: pd.DataFrame,
    *,
    value_col: str,
    cfg: KernelConfig,
    state_filter: str | None,
) -> tuple[Float[Array, "T B R"], Bool[Array, "T B R"]]:
    """Pivot a long target frame to a dense ``[T, B, R]`` array + presence mask.

    Missing cells are NaN in the values array and False in the presence mask.
    Rows whose brand / region / period lies outside the configured universe
    are silently dropped — upstream validation should catch them first.
    """
    if state_filter is not None:
        df = df.loc[df["state_var"] == state_filter]
    brand_idx = {b: i for i, b in enumerate(cfg.brand_names)}
    region_idx = {r: i for i, r in enumerate(cfg.region_names)}
    shape = (cfg.horizon, cfg.n_brands, cfg.n_regions)
    values = np.full(shape, np.nan, dtype=np.float64)
    present = np.zeros(shape, dtype=bool)
    for row in df.itertuples(index=False):
        t = int(row.period)  # type: ignore[arg-type]
        b = str(row.brand)
        r = str(row.region)
        if not (0 <= t < cfg.horizon):
            continue
        bi = brand_idx.get(b)
        ri = region_idx.get(r)
        if bi is None or ri is None:
            continue
        values[t, bi, ri] = float(getattr(row, value_col))
        present[t, bi, ri] = True
    return jnp.asarray(values), jnp.asarray(present)


def project_target_frames(
    *,
    cfg: KernelConfig,
    sales: pd.DataFrame | None = None,
    share: pd.DataFrame | None = None,
    funnel: pd.DataFrame | None = None,
    spec: MomentSpec | None = None,
) -> ProjectedTargets:
    """Align observed target frames to the simulated moment layout.

    Each argument is the validated frame from the corresponding loader. Pass
    ``None`` (or an empty frame) for a target you don't have — its block is
    filled with NaNs and the presence mask is False there so the SMM loss
    can ignore it cleanly.
    """
    if spec is None:
        spec = DEFAULT_SPEC
    frames: dict[str, pd.DataFrame | None] = {
        "sales": sales,
        "share": share,
        "funnel": funnel,
    }
    parts_values: list[Float[Array, "..."]] = []
    parts_presence: list[Bool[Array, "..."]] = []
    names: list[str] = []
    block_spec: list[tuple[str, int, int]] = []
    offset = 0
    expected_shape = (cfg.horizon, cfg.n_brands, cfg.n_regions)

    for block in spec.blocks:
        if block not in _KERNEL_OUTPUT_ATTR:
            raise ValueError(f"Unknown block {block!r}")
        frame_name, value_col, state_filter = _TARGET_MAP[block]
        df = frames.get(frame_name)
        if df is None or df.empty:
            vals = jnp.full(expected_shape, jnp.nan)
            pres = jnp.zeros(expected_shape, dtype=bool)
        else:
            vals, pres = _pivot_tbr(
                df, value_col=value_col, cfg=cfg, state_filter=state_filter
            )
        flat_v = vals.reshape(-1)
        flat_p = pres.reshape(-1)
        parts_values.append(flat_v)
        parts_presence.append(flat_p)
        names.extend(_block_names(block, cfg))
        block_spec.append((block, offset, offset + flat_v.size))
        offset += flat_v.size

    values = jnp.concatenate(parts_values) if parts_values else jnp.zeros((0,))
    presence = (
        jnp.concatenate(parts_presence)
        if parts_presence
        else jnp.zeros((0,), dtype=bool)
    )
    moments = Moments(
        values=values,
        names=tuple(names),
        block_spec=tuple(block_spec),
    )
    return ProjectedTargets(moments=moments, presence=presence)
