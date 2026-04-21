"""Test dataset -> KernelInputs adapter."""

from __future__ import annotations

import jax.numpy as jnp
import pandas as pd
import pytest
from abm.config import (
    BrandUniverse,
    CalibrationBounds,
    ChannelConfig,
    ChannelUniverse,
    ConfigBundle,
    FrequencyCapConfig,
    ParameterPriors,
    ProductUniverse,
    RegionUniverse,
)
from abm.io.adapter import DatasetFrames, build_kernel_inputs


def _channel(name: str) -> ChannelConfig:
    return ChannelConfig(
        name=name,
        cpm_reference=10.0,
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
        channels=ChannelUniverse(
            names=("tv", "digital"),
            channels={"tv": _channel("tv"), "digital": _channel("digital")},
        ),
        frequency_caps=FrequencyCapConfig(caps={"tv": 3, "digital": 8}),
        priors=ParameterPriors(),
        bounds=CalibrationBounds(),
    )


def _frames() -> DatasetFrames:
    spend = pd.DataFrame(
        {
            "period": [0, 0, 1, 1, 0, 1],
            "brand": ["a", "a", "a", "a", "b", "b"],
            "region": ["national"] * 6,
            "channel": ["tv", "digital", "tv", "digital", "tv", "tv"],
            "spend": [100.0, 50.0, 120.0, 60.0, 80.0, 90.0],
        }
    )
    price = pd.DataFrame(
        {
            "period": [0, 0, 1, 1],
            "brand": ["a", "b", "a", "b"],
            "region": ["national"] * 4,
            "price": [9.99, 7.49, 9.99, 7.49],
        }
    )
    agents = pd.DataFrame(
        {
            "agent_id": [0, 1, 2, 3],
            "region": ["national"] * 4,
            "segment": ["y", "z", "y", "z"],
        }
    )
    channel_prefs = pd.DataFrame(
        {
            "agent_id": [0, 0, 1, 1, 2, 2, 3, 3],
            "channel": ["tv", "digital", "tv", "digital", "tv", "digital", "tv", "digital"],
            "weight": [0.6, 0.4, 0.3, 0.7, 0.5, 0.5, 0.8, 0.2],
        }
    )
    brand_affinity = pd.DataFrame(
        {
            "agent_id": [0, 0, 1, 1, 2, 2, 3, 3],
            "brand": ["a", "b", "a", "b", "a", "b", "a", "b"],
            "affinity": [0.6, 0.4, 0.2, 0.8, 0.5, 0.5, 0.9, 0.1],
        }
    )
    return DatasetFrames(
        spend=spend,
        price=price,
        macro=None,
        agents=agents,
        agent_channel_prefs=channel_prefs,
        agent_brand_affinity=brand_affinity,
    )


def test_adapter_produces_correct_shapes() -> None:
    cfg, inputs = build_kernel_inputs(frames=_frames(), bundle=_bundle())
    assert cfg.horizon == 2
    assert cfg.n_brands == 2
    assert cfg.n_regions == 1   # degenerate axis preserved
    assert cfg.n_channels == 2
    assert cfg.n_agents == 4
    assert cfg.n_macro == 1     # shape-stable: M>=1 even when no macro data

    assert inputs.media_spend.shape == (2, 2, 1, 2)
    assert inputs.pricing.shape == (2, 2, 1)
    assert inputs.external_factors.shape == (2, 1)
    assert inputs.agent_channel_prefs.shape == (4, 2)
    assert inputs.agent_brand_affinity.shape == (4, 2)


def test_spend_densification_values() -> None:
    _, inputs = build_kernel_inputs(frames=_frames(), bundle=_bundle())
    # Period 0, brand 'a' (index 0), region 0, channel 'tv' (index 0) = 100.0
    assert float(inputs.media_spend[0, 0, 0, 0]) == 100.0
    # Period 0, brand 'b', channel 'digital' = 0 (not in frame)
    assert float(inputs.media_spend[0, 1, 0, 1]) == 0.0
    # Period 1, brand 'b', channel 'tv' = 90.0
    assert float(inputs.media_spend[1, 1, 0, 0]) == 90.0


def test_price_defaults_neutral_when_missing() -> None:
    frames = _frames()
    # Drop one brand-region cell; adapter should still fill a neutral 1.0
    frames = DatasetFrames(
        spend=frames.spend,
        price=frames.price.iloc[:2].reset_index(drop=True),  # only period 0
        macro=None,
        agents=frames.agents,
        agent_channel_prefs=frames.agent_channel_prefs,
        agent_brand_affinity=frames.agent_brand_affinity,
    )
    _, inputs = build_kernel_inputs(frames=frames, bundle=_bundle())
    # Missing cell -> filled 1.0
    assert float(inputs.pricing[1, 0, 0]) == 1.0


def test_rejects_unknown_region_in_agents() -> None:
    frames = _frames()
    bad_agents = frames.agents.copy()
    bad_agents.loc[0, "region"] = "mars"
    frames = DatasetFrames(
        spend=frames.spend,
        price=frames.price,
        macro=None,
        agents=bad_agents,
        agent_channel_prefs=frames.agent_channel_prefs,
        agent_brand_affinity=frames.agent_brand_affinity,
    )
    with pytest.raises(ValueError, match="unknown regions"):
        build_kernel_inputs(frames=frames, bundle=_bundle())


def test_outputs_are_jax_arrays() -> None:
    _, inputs = build_kernel_inputs(frames=_frames(), bundle=_bundle())
    assert isinstance(inputs.media_spend, jnp.ndarray)
    assert inputs.media_spend.dtype == jnp.float32
