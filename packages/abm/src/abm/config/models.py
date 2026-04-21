"""Pydantic v2 config models.

Analyst knobs — priors, bounds, scenario definitions, channel metadata — live
here, not in Parquet. Tabular observational data lives in
:mod:`abm.io.schemas`. The split is enforced by shape, not convention: if it
has a meaningful row-per-period / row-per-agent dimension, it is data.

Every model is ``frozen=True`` so the config bundle is hashable and safe
to share across processes.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _Frozen(BaseModel):
    """Base class for frozen, extra='forbid' pydantic models.

    ``strict=False`` so YAML lists coerce to ``tuple`` annotations and plain
    ints coerce to ``float``; ``frozen=True`` still guarantees immutability
    at the model level.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")


# ---------------------------------------------------------------------------
# Universe declarations (brand / region / product / channel catalogs)
# ---------------------------------------------------------------------------


class BrandUniverse(_Frozen):
    """Universe of brands and their stable metadata.

    Time-varying brand attributes (tracker scores, distribution) go in Parquet.
    """

    names: tuple[str, ...] = Field(min_length=1)
    display_names: dict[str, str] = Field(default_factory=dict)
    focal_brands: tuple[str, ...] = Field(
        default=(),
        description="Subset of names that are own-brand (vs competitor). Empty => all focal.",
    )


class RegionUniverse(_Frozen):
    """Universe of regions with stable attributes (cost indices, population)."""

    names: tuple[str, ...] = Field(min_length=1)
    population: dict[str, int] = Field(default_factory=dict)
    cost_of_living_index: dict[str, float] = Field(default_factory=dict)


class ProductUniverse(_Frozen):
    """Products / SKUs within each brand."""

    names: tuple[str, ...] = Field(default=("default",), min_length=1)


# ---------------------------------------------------------------------------
# Channel metadata
# ---------------------------------------------------------------------------


class ChannelConfig(_Frozen):
    """Per-channel fixed attributes and literature-grounded priors.

    These enter the kernel only as priors / fixed constants; they are not
    learnable. The learnable adstock / Hill lives in
    :class:`abm.config.models.MediaResponsePriors` and ultimately in
    :class:`abm.kernel.types.MediaResponseParams`.
    """

    name: str
    display_name: str | None = None

    cpm_reference: float = Field(gt=0.0, description="Reference CPM in currency units.")
    reach_curve_kind: Literal["log", "linear", "concave"] = "log"

    # Literature-prior means used as starting points for SBI / HM
    adstock_decay_prior_mean: float = Field(ge=0.0, lt=1.0)
    adstock_decay_prior_sd: float = Field(gt=0.0)
    hill_shape_prior_mean: float = Field(gt=0.0)
    hill_shape_prior_sd: float = Field(gt=0.0)
    hill_half_sat_prior_mean: float = Field(gt=0.0)
    hill_half_sat_prior_sd: float = Field(gt=0.0)


class ChannelUniverse(_Frozen):
    """Full channel catalog.

    Kept alongside :class:`ChannelConfig` because the kernel needs both the
    ordered name tuple and the per-channel config; each channel pulls from
    ``channels[name]``.
    """

    names: tuple[str, ...] = Field(min_length=1)
    channels: dict[str, ChannelConfig]


# ---------------------------------------------------------------------------
# Frequency caps, segment modifiers, creative priors
# ---------------------------------------------------------------------------


class FrequencyCapConfig(_Frozen):
    """Per-channel frequency cap (max exposures per agent per period)."""

    caps: dict[str, int] = Field(description="Channel -> cap per period (0 means no cap).")


class SegmentModifiers(_Frozen):
    """Multiplicative modifiers on response parameters per demographic segment."""

    segments: tuple[str, ...] = Field(min_length=1)
    awareness_decay_mult: dict[str, float] = Field(default_factory=dict)
    consideration_gain_mult: dict[str, float] = Field(default_factory=dict)
    purchase_gain_mult: dict[str, float] = Field(default_factory=dict)


class CreativeEffectivenessPriors(_Frozen):
    """Per-creative-asset effectiveness priors."""

    creative_ids: tuple[str, ...]
    effectiveness_mean: dict[str, float] = Field(default_factory=dict)
    effectiveness_sd: dict[str, float] = Field(default_factory=dict)


class SegmentMessageAffinity(_Frozen):
    """How well each creative message resonates with each segment."""

    affinity: dict[str, dict[str, float]] = Field(
        description="segment -> creative_id -> affinity multiplier in [0, 2].",
    )


# ---------------------------------------------------------------------------
# Priors + calibration bounds (the SBI + HM consume these)
# ---------------------------------------------------------------------------


class UniformPrior(_Frozen):
    kind: Literal["uniform"] = "uniform"
    low: float
    high: float


class NormalPrior(_Frozen):
    kind: Literal["normal"] = "normal"
    loc: float
    scale: float = Field(gt=0.0)


class LogNormalPrior(_Frozen):
    kind: Literal["lognormal"] = "lognormal"
    loc: float
    scale: float = Field(gt=0.0)


class BetaPrior(_Frozen):
    kind: Literal["beta"] = "beta"
    alpha: float = Field(gt=0.0)
    beta: float = Field(gt=0.0)


Prior = UniformPrior | NormalPrior | LogNormalPrior | BetaPrior


class MediaResponsePriors(_Frozen):
    """Priors on adstock / Hill per channel.

    Defaults are literature-derived; analysts override per-channel in YAML.
    Adstock decay typically Beta-distributed peaking at 0.3-0.7 (weekly);
    Hill half-saturation scaled to median channel spend; Hill shape ~1-2.
    """

    adstock_decay: dict[str, Prior] = Field(default_factory=dict)
    hill_shape: dict[str, Prior] = Field(default_factory=dict)
    hill_half_sat: dict[str, Prior] = Field(default_factory=dict)


class StateParamPriors(_Frozen):
    awareness_decay: Prior = BetaPrior(alpha=2.0, beta=3.0)
    consideration_gain: Prior = BetaPrior(alpha=2.0, beta=3.0)
    purchase_gain: Prior = BetaPrior(alpha=2.0, beta=3.0)
    fatigue_saturation: Prior = LogNormalPrior(loc=0.0, scale=0.5)


class ChoiceParamPriors(_Frozen):
    mnl_scale: Prior = LogNormalPrior(loc=0.0, scale=0.3)
    outside_option_intercept: Prior = NormalPrior(loc=0.0, scale=1.0)


class HierarchicalPriors(_Frozen):
    """Pool SDs for brand / region partial pooling."""

    purchase_gain_brand_pool_sd: Prior = LogNormalPrior(loc=-2.0, scale=0.5)
    purchase_gain_region_pool_sd: Prior = LogNormalPrior(loc=-2.0, scale=0.5)


class ParameterPriors(_Frozen):
    """Aggregate priors. SBI and HM consume this directly."""

    state: StateParamPriors = StateParamPriors()
    choice: ChoiceParamPriors = ChoiceParamPriors()
    media_response: MediaResponsePriors = MediaResponsePriors()
    hierarchical: HierarchicalPriors = HierarchicalPriors()


class CalibrationBounds(_Frozen):
    """Hard bounds passed to optimisers (CMA-ES, L-BFGS) + HM proposal boxes."""

    state: dict[str, tuple[float, float]] = Field(default_factory=dict)
    choice: dict[str, tuple[float, float]] = Field(default_factory=dict)
    media_response: dict[str, tuple[float, float]] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Scenario (counterfactual specification)
# ---------------------------------------------------------------------------


class SpendMultiplier(_Frozen):
    """Multiply spend for (brand?, region?, channel?) by ``factor`` over period range."""

    brand: str | None = None
    region: str | None = None
    channel: str | None = None
    period_start: int = Field(ge=0)
    period_end: int = Field(ge=0, description="Inclusive end period.")
    factor: float = Field(ge=0.0)


class Scenario(_Frozen):
    """Counterfactual spec. Scenarios are a diff against a baseline config bundle.

    The ``support_distance`` and ``envelope_class`` fields are populated at
    scenario-construction time by :mod:`abm.validation.support_distance` (T4.11);
    a scenario marked ``outside`` cannot be submitted without
    ``acknowledged_extrapolation=True``. That check is enforced at the API
    boundary, not here — this model just carries the badges.
    """

    name: str
    description: str = ""
    baseline_config_id: str | None = None

    spend_multipliers: tuple[SpendMultiplier, ...] = ()

    support_distance: float | None = Field(
        default=None,
        description="Mahalanobis distance vs training design (populated by support-distance check).",
    )
    envelope_class: Literal["inside", "boundary", "outside"] | None = None
    acknowledged_extrapolation: bool = False


__all__ = [
    "BetaPrior",
    "BrandUniverse",
    "CalibrationBounds",
    "ChannelConfig",
    "ChannelUniverse",
    "ChoiceParamPriors",
    "CreativeEffectivenessPriors",
    "FrequencyCapConfig",
    "HierarchicalPriors",
    "LogNormalPrior",
    "MediaResponsePriors",
    "NormalPrior",
    "ParameterPriors",
    "Prior",
    "ProductUniverse",
    "RegionUniverse",
    "Scenario",
    "SegmentMessageAffinity",
    "SegmentModifiers",
    "SpendMultiplier",
    "StateParamPriors",
    "UniformPrior",
]
