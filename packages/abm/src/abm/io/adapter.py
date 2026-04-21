"""Dataset + ConfigBundle -> (KernelConfig, KernelInputs) adapter.

Long-format pandas DataFrames (validated by pandera in
:mod:`abm.io.schemas`) plus the typed :class:`~abm.config.ConfigBundle`
are densified into the shape-stable JAX arrays that the kernel consumes.

Axis ordering is fixed by the ``ConfigBundle`` tuples: index ``b`` means the
``b``-th entry in ``bundle.brands.names``, etc. Any lookup by name routes
through these tuples so the kernel never sees a string inside a hot loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
import pandas as pd

from abm.config import ConfigBundle
from abm.kernel.types import KernelConfig, KernelInputs

from .schemas import (
    AgentBrandAffinity,
    AgentChannelPrefs,
    AgentFrame,
    MacroFrame,
    PriceFrame,
    SpendFrame,
)


@dataclass(frozen=True)
class DatasetFrames:
    """Tabular inputs, each already pandera-validated.

    Optional frames default to None; the adapter fills sensible zeros when
    absent so the kernel shape is stable.
    """

    spend: pd.DataFrame
    price: pd.DataFrame
    macro: pd.DataFrame | None
    agents: pd.DataFrame
    agent_channel_prefs: pd.DataFrame
    agent_brand_affinity: pd.DataFrame

    def validated(self) -> "DatasetFrames":
        return DatasetFrames(
            spend=SpendFrame.validate(self.spend),
            price=PriceFrame.validate(self.price),
            macro=None if self.macro is None else MacroFrame.validate(self.macro),
            agents=AgentFrame.validate(self.agents),
            agent_channel_prefs=AgentChannelPrefs.validate(self.agent_channel_prefs),
            agent_brand_affinity=AgentBrandAffinity.validate(self.agent_brand_affinity),
        )


# ---------------------------------------------------------------------------
# Densification helpers
# ---------------------------------------------------------------------------


def _period_range(spend: pd.DataFrame, price: pd.DataFrame) -> int:
    """Horizon = max period across all period-indexed frames + 1."""
    periods = pd.concat([spend["period"], price["period"]])
    return int(periods.max()) + 1


def _index_map(names: tuple[str, ...]) -> dict[str, int]:
    return {n: i for i, n in enumerate(names)}


def _densify_spend(
    spend: pd.DataFrame,
    T: int,
    brands: tuple[str, ...],
    regions: tuple[str, ...],
    channels: tuple[str, ...],
) -> np.ndarray:
    """Long SpendFrame -> dense [T B R K] array. Missing cells = 0.0."""
    bm, rm, cm = _index_map(brands), _index_map(regions), _index_map(channels)
    t_idx = spend["period"].to_numpy(dtype=np.int64)
    b_idx = spend["brand"].map(bm).to_numpy(dtype=np.int64)
    r_idx = spend["region"].map(rm).to_numpy(dtype=np.int64)
    c_idx = spend["channel"].map(cm).to_numpy(dtype=np.int64)
    values = spend["spend"].to_numpy(dtype=np.float32)
    out = np.zeros((T, len(brands), len(regions), len(channels)), dtype=np.float32)
    out[t_idx, b_idx, r_idx, c_idx] = values
    return out


def _densify_price(
    price: pd.DataFrame, T: int, brands: tuple[str, ...], regions: tuple[str, ...]
) -> np.ndarray:
    """Long PriceFrame -> dense [T B R]. Missing cells left as 1.0 (neutral)."""
    bm, rm = _index_map(brands), _index_map(regions)
    t_idx = price["period"].to_numpy(dtype=np.int64)
    b_idx = price["brand"].map(bm).to_numpy(dtype=np.int64)
    r_idx = price["region"].map(rm).to_numpy(dtype=np.int64)
    values = price["price"].to_numpy(dtype=np.float32)
    out = np.ones((T, len(brands), len(regions)), dtype=np.float32)
    out[t_idx, b_idx, r_idx] = values
    return out


def _densify_macro(
    macro: pd.DataFrame | None, T: int
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Long MacroFrame -> dense [T M] array. Always produces M >= 1 (shape-stable).

    When ``macro`` is None we produce a single zero column; the kernel's
    ``macro_kappa`` will match.
    """
    if macro is None or macro.empty:
        return np.zeros((T, 1), dtype=np.float32), ("_none",)
    macro_vars = tuple(sorted(macro["macro_var"].unique()))
    mm = _index_map(macro_vars)
    t_idx = macro["period"].to_numpy(dtype=np.int64)
    m_idx = macro["macro_var"].map(mm).to_numpy(dtype=np.int64)
    values = macro["value"].to_numpy(dtype=np.float32)
    out = np.zeros((T, len(macro_vars)), dtype=np.float32)
    out[t_idx, m_idx] = values
    return out, macro_vars


def _agent_region_idx(agents: pd.DataFrame, regions: tuple[str, ...]) -> np.ndarray:
    rm = _index_map(regions)
    missing = set(agents["region"]) - set(regions)
    if missing:
        raise ValueError(f"agents reference unknown regions: {sorted(missing)}")
    arr: np.ndarray = agents["region"].map(rm).to_numpy(dtype=np.int32)
    return arr


def _agent_segment_idx(agents: pd.DataFrame) -> np.ndarray:
    """Segments are data-defined (not in config); map to a 0-based index per dataset."""
    segments = sorted(agents["segment"].unique())
    sm = {s: i for i, s in enumerate(segments)}
    arr: np.ndarray = agents["segment"].map(sm).to_numpy(dtype=np.int32)
    return arr


def _agent_channel_pref_matrix(
    prefs: pd.DataFrame, n_agents: int, channels: tuple[str, ...]
) -> np.ndarray:
    cm = _index_map(channels)
    a_idx = prefs["agent_id"].to_numpy(dtype=np.int64)
    c_idx = prefs["channel"].map(cm).to_numpy(dtype=np.int64)
    values = prefs["weight"].to_numpy(dtype=np.float32)
    out = np.zeros((n_agents, len(channels)), dtype=np.float32)
    out[a_idx, c_idx] = values
    return out


def _agent_brand_affinity_matrix(
    aff: pd.DataFrame, n_agents: int, brands: tuple[str, ...]
) -> np.ndarray:
    bm = _index_map(brands)
    a_idx = aff["agent_id"].to_numpy(dtype=np.int64)
    b_idx = aff["brand"].map(bm).to_numpy(dtype=np.int64)
    values = aff["affinity"].to_numpy(dtype=np.float32)
    out = np.zeros((n_agents, len(brands)), dtype=np.float32)
    out[a_idx, b_idx] = values
    return out


# ---------------------------------------------------------------------------
# Top-level adapter
# ---------------------------------------------------------------------------


def build_kernel_inputs(
    *,
    frames: DatasetFrames,
    bundle: ConfigBundle,
    time_step: str = "week",
) -> tuple[KernelConfig, KernelInputs]:
    """Validate frames + materialise into JAX arrays plus a :class:`KernelConfig`.

    Shape-stable: degenerate axes (single region, single product, no macro)
    still produce ``R=1``, ``P=1``, ``M=1`` arrays so the kernel's JIT cache
    key is a function of real config differences, not dataset trivia.
    """
    frames = frames.validated()

    brands = bundle.brands.names
    regions = bundle.regions.names
    products = bundle.products.names
    channels = bundle.channels.names
    n_agents = int(frames.agents["agent_id"].max()) + 1

    T = _period_range(frames.spend, frames.price)

    spend_arr = _densify_spend(frames.spend, T, brands, regions, channels)
    price_arr = _densify_price(frames.price, T, brands, regions)
    macro_arr, macro_vars = _densify_macro(frames.macro, T)

    agent_region = _agent_region_idx(frames.agents, regions)
    agent_segment = _agent_segment_idx(frames.agents)
    agent_channel_prefs = _agent_channel_pref_matrix(
        frames.agent_channel_prefs, n_agents, channels
    )
    agent_brand_affinity = _agent_brand_affinity_matrix(
        frames.agent_brand_affinity, n_agents, brands
    )

    kcfg = KernelConfig(
        horizon=T,
        time_step=time_step,        # type: ignore[arg-type]
        n_brands=len(brands),
        n_regions=len(regions),
        n_products=len(products),
        n_channels=len(channels),
        n_agents=n_agents,
        n_macro=len(macro_vars),
        brand_names=brands,
        region_names=regions,
        product_names=products,
        channel_names=channels,
    )

    inputs = KernelInputs(
        media_spend=jnp.asarray(spend_arr),
        pricing=jnp.asarray(price_arr),
        external_factors=jnp.asarray(macro_arr),
        agent_region_idx=jnp.asarray(agent_region),
        agent_segment_idx=jnp.asarray(agent_segment),
        agent_channel_prefs=jnp.asarray(agent_channel_prefs),
        agent_brand_affinity=jnp.asarray(agent_brand_affinity),
    )

    return kcfg, inputs


__all__ = ["DatasetFrames", "build_kernel_inputs"]
