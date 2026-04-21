"""Pandera schemas for tabular (Parquet) inputs.

**Tabular only.** Analyst configuration (frequency caps, channel priors,
calibration bounds) lives in YAML / pydantic under :mod:`abm.config`, not here.
If a proposal would add a frame with only a handful of rows and no
time/entity index, it belongs in config.

Every schema produces a validated ``pandas.DataFrame`` on entry; the adapter
in T1.5 materialises these into the JAX arrays that :class:`abm.kernel.types.KernelInputs`
expects.
"""

from __future__ import annotations

import pandera.pandas as pa
from pandera.typing import Series

# ---------------------------------------------------------------------------
# Market data (T x B x R tensors, long format)
# ---------------------------------------------------------------------------


class SpendFrame(pa.DataFrameModel):
    """Per-period, per-(brand, region, channel) gross spend in currency units."""

    period: Series[int] = pa.Field(ge=0, description="Period index, 0-based.")
    brand: Series[str] = pa.Field(description="Brand name; must appear in BrandUniverse config.")
    region: Series[str] = pa.Field(description="Region name; must appear in RegionUniverse config.")
    channel: Series[str] = pa.Field(description="Channel name; must appear in channels config.")
    spend: Series[float] = pa.Field(ge=0.0, description="Spend in currency units.")

    class Config:
        strict = True
        coerce = True
        unique = ["period", "brand", "region", "channel"]


class PriceFrame(pa.DataFrameModel):
    """Unit price per period, brand, region."""

    period: Series[int] = pa.Field(ge=0)
    brand: Series[str]
    region: Series[str]
    price: Series[float] = pa.Field(gt=0.0)

    class Config:
        strict = True
        coerce = True
        unique = ["period", "brand", "region"]


class MacroFrame(pa.DataFrameModel):
    """External covariates (macro, weather, category demand).

    ``cadence`` is how often the underlying series is observed;
    weekly series have ``cadence='week'``, monthly ``cadence='month'``.
    The observation model (MIDAS / Chow-Lin) aggregates sub-period
    simulator outputs to the cadence for loss computation.
    """

    period: Series[int] = pa.Field(ge=0)
    macro_var: Series[str]
    value: Series[float]
    cadence: Series[str] = pa.Field(isin=["week", "month", "quarter"])

    class Config:
        strict = True
        coerce = True
        unique = ["period", "macro_var"]


class CreativeFlightingFrame(pa.DataFrameModel):
    """Which creative asset flights on which channel each period.

    Effectiveness priors per-asset live in YAML config; this frame just
    records the flighting schedule.
    """

    period: Series[int] = pa.Field(ge=0)
    brand: Series[str]
    channel: Series[str]
    creative_id: Series[str]
    weight: Series[float] = pa.Field(ge=0.0, le=1.0, default=1.0)

    class Config:
        strict = True
        coerce = True


# ---------------------------------------------------------------------------
# Agent frames (per-agent attributes; N rows)
# ---------------------------------------------------------------------------


class AgentFrame(pa.DataFrameModel):
    """Core agent table: identity, region, segment."""

    agent_id: Series[int] = pa.Field(ge=0, unique=True)
    region: Series[str]
    segment: Series[str]

    class Config:
        strict = True
        coerce = True


class AgentChannelPrefs(pa.DataFrameModel):
    """Per-agent channel exposure weights."""

    agent_id: Series[int] = pa.Field(ge=0)
    channel: Series[str]
    weight: Series[float] = pa.Field(ge=0.0, description="Relative exposure propensity.")

    class Config:
        strict = True
        coerce = True
        unique = ["agent_id", "channel"]


class AgentBrandAffinity(pa.DataFrameModel):
    """Per-agent prior affinity for each brand (seeds initial awareness)."""

    agent_id: Series[int] = pa.Field(ge=0)
    brand: Series[str]
    affinity: Series[float] = pa.Field(ge=0.0, le=1.0)

    class Config:
        strict = True
        coerce = True
        unique = ["agent_id", "brand"]


class AgentPriceSensitivity(pa.DataFrameModel):
    """Per-agent price sensitivity coefficient (enters MNL choice utility)."""

    agent_id: Series[int] = pa.Field(ge=0, unique=True)
    price_sensitivity: Series[float]

    class Config:
        strict = True
        coerce = True


class AgentBrandAccess(pa.DataFrameModel):
    """Binary availability: does agent have access to brand's retail channel?"""

    agent_id: Series[int] = pa.Field(ge=0)
    brand: Series[str]
    has_access: Series[bool]

    class Config:
        strict = True
        coerce = True
        unique = ["agent_id", "brand"]


# ---------------------------------------------------------------------------
# Calibration target frames
# ---------------------------------------------------------------------------


class BrandSalesTarget(pa.DataFrameModel):
    """Observed unit sales per (period, brand, region)."""

    period: Series[int] = pa.Field(ge=0)
    brand: Series[str]
    region: Series[str]
    sales: Series[float] = pa.Field(ge=0.0)

    class Config:
        strict = True
        coerce = True
        unique = ["period", "brand", "region"]


class BrandShareTarget(pa.DataFrameModel):
    """Observed market share per (period, brand, region), in [0, 1].

    ``n_panel`` is optional: scanner-derived shares carry no panel count,
    whereas survey-derived shares do. The loader fills a default and emits
    a diagnostic when the column is absent (see :mod:`abm.io.targets`).
    """

    period: Series[int] = pa.Field(ge=0)
    brand: Series[str]
    region: Series[str]
    share: Series[float] = pa.Field(ge=0.0, le=1.0)
    n_panel: Series[int] | None = pa.Field(gt=0)

    class Config:
        strict = True
        coerce = True
        unique = ["period", "brand", "region"]


class FunnelTarget(pa.DataFrameModel):
    """Survey funnel readouts (awareness, consideration, intent).

    ``n_panel`` is the panel size backing each estimate; it enters the SMM
    loss via the analytic inverse-variance weight ``w = n / [p(1-p)]``.
    Optional here so the loader can fill a default + emit a diagnostic when
    missing — never silently assume survey variance.
    """

    period: Series[int] = pa.Field(ge=0)
    brand: Series[str]
    region: Series[str]
    state_var: Series[str] = pa.Field(isin=["awareness", "consideration", "purchase_intent"])
    value: Series[float] = pa.Field(ge=0.0, le=1.0)
    n_panel: Series[int] | None = pa.Field(gt=0)

    class Config:
        strict = True
        coerce = True
        unique = ["period", "brand", "region", "state_var"]


class SwitchingTarget(pa.DataFrameModel):
    """Observed brand-switching transitions (brand_from -> brand_to) per period.

    One row per (period, region, brand_from, brand_to) cell; ``n`` is the
    number of switchers observed in the panel.
    """

    period: Series[int] = pa.Field(ge=0)
    region: Series[str]
    brand_from: Series[str]
    brand_to: Series[str]
    n: Series[int] = pa.Field(ge=0)

    class Config:
        strict = True
        coerce = True
        unique = ["period", "region", "brand_from", "brand_to"]


__all__ = [
    "AgentBrandAccess",
    "AgentBrandAffinity",
    "AgentChannelPrefs",
    "AgentFrame",
    "AgentPriceSensitivity",
    "BrandSalesTarget",
    "BrandShareTarget",
    "CreativeFlightingFrame",
    "FunnelTarget",
    "MacroFrame",
    "PriceFrame",
    "SpendFrame",
    "SwitchingTarget",
]
