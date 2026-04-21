"""ConfigBundle: the full set of analyst-owned config for a dataset.

The bundle is constructed by the YAML loader (T1.4) from one YAML per model.
It is frozen, hashable, and passed into :class:`abm.kernel.types.KernelInputs`
via the adapter in T1.5.
"""

from __future__ import annotations

from pydantic import ConfigDict

from .models import (
    BrandUniverse,
    CalibrationBounds,
    ChannelUniverse,
    CreativeEffectivenessPriors,
    FrequencyCapConfig,
    ParameterPriors,
    ProductUniverse,
    RegionUniverse,
    _Frozen,
)


class ConfigBundle(_Frozen):
    """All config for a dataset, as a single typed object."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    brands: BrandUniverse
    regions: RegionUniverse
    products: ProductUniverse
    channels: ChannelUniverse
    frequency_caps: FrequencyCapConfig
    priors: ParameterPriors
    bounds: CalibrationBounds
    creative_priors: CreativeEffectivenessPriors | None = None


__all__ = ["ConfigBundle"]
