"""Test pydantic config models: frozen, strict, roundtrip, validation."""

from __future__ import annotations

import pytest
from abm.config import (
    BetaPrior,
    BrandUniverse,
    CalibrationBounds,
    ChannelConfig,
    ChannelUniverse,
    ConfigBundle,
    CreativeEffectivenessPriors,
    FrequencyCapConfig,
    LogNormalPrior,
    NormalPrior,
    ParameterPriors,
    ProductUniverse,
    RegionUniverse,
    Scenario,
    SpendMultiplier,
    UniformPrior,
)
from pydantic import ValidationError


def _tv_channel(name: str = "tv") -> ChannelConfig:
    return ChannelConfig(
        name=name,
        cpm_reference=20.0,
        reach_curve_kind="log",
        adstock_decay_prior_mean=0.5,
        adstock_decay_prior_sd=0.15,
        hill_shape_prior_mean=1.5,
        hill_shape_prior_sd=0.5,
        hill_half_sat_prior_mean=1.0,
        hill_half_sat_prior_sd=0.3,
    )


def _bundle() -> ConfigBundle:
    return ConfigBundle(
        brands=BrandUniverse(names=("a", "b")),
        regions=RegionUniverse(names=("national",)),
        products=ProductUniverse(),
        channels=ChannelUniverse(names=("tv",), channels={"tv": _tv_channel()}),
        frequency_caps=FrequencyCapConfig(caps={"tv": 3}),
        priors=ParameterPriors(),
        bounds=CalibrationBounds(),
    )


def test_bundle_roundtrip() -> None:
    b = _bundle()
    dumped = b.model_dump()
    reloaded = ConfigBundle.model_validate(dumped)
    assert reloaded == b


def test_bundle_is_frozen() -> None:
    b = _bundle()
    with pytest.raises(ValidationError):
        b.brands = BrandUniverse(names=("x",))  # type: ignore[misc]


def test_bundle_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ConfigBundle.model_validate({**_bundle().model_dump(), "junk_key": 42})


def test_brand_universe_requires_at_least_one() -> None:
    with pytest.raises(ValidationError):
        BrandUniverse(names=())


def test_channel_config_rejects_bad_adstock_prior() -> None:
    with pytest.raises(ValidationError):
        ChannelConfig(
            name="tv",
            cpm_reference=10.0,
            adstock_decay_prior_mean=1.5,  # out of [0, 1)
            adstock_decay_prior_sd=0.1,
            hill_shape_prior_mean=1.0,
            hill_shape_prior_sd=0.1,
            hill_half_sat_prior_mean=1.0,
            hill_half_sat_prior_sd=0.1,
        )


def test_priors_discriminated_union() -> None:
    """Priors accept any of the four kinds."""
    ParameterPriors(
        state={
            "awareness_decay": UniformPrior(low=0.0, high=1.0),
        }  # type: ignore[arg-type]
    )


def test_default_priors_load() -> None:
    p = ParameterPriors()
    assert isinstance(p.state.awareness_decay, BetaPrior)
    assert isinstance(p.choice.mnl_scale, LogNormalPrior)
    assert isinstance(p.choice.outside_option_intercept, NormalPrior)


def test_scenario_carries_support_badge() -> None:
    s = Scenario(
        name="cut_tv_20",
        spend_multipliers=(
            SpendMultiplier(channel="tv", period_start=0, period_end=51, factor=0.8),
        ),
        support_distance=1.2,
        envelope_class="inside",
    )
    assert s.envelope_class == "inside"
    assert s.acknowledged_extrapolation is False


def test_scenario_rejects_negative_factor() -> None:
    with pytest.raises(ValidationError):
        SpendMultiplier(channel="tv", period_start=0, period_end=5, factor=-0.1)


def test_creative_priors_optional() -> None:
    b = _bundle()
    with_cp = b.model_copy(
        update={
            "creative_priors": CreativeEffectivenessPriors(creative_ids=("ad1",)),
        }
    )
    assert with_cp.creative_priors is not None
