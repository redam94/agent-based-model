"""Test pandera schemas: round-trip, reject malformed, Parquet round-trip."""

from __future__ import annotations

import pandas as pd
import pandera as pa_core
import pytest
from abm.io.schemas import (
    AgentFrame,
    BrandSalesTarget,
    BrandShareTarget,
    FunnelTarget,
    MacroFrame,
    PriceFrame,
    SpendFrame,
    SwitchingTarget,
)

# ---------------------------------------------------------------------------
# Valid fixtures
# ---------------------------------------------------------------------------


def _valid_spend() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "period": [0, 0, 1, 1],
            "brand": ["a", "b", "a", "b"],
            "region": ["national", "national", "national", "national"],
            "channel": ["tv", "tv", "tv", "tv"],
            "spend": [100.0, 50.0, 120.0, 40.0],
        }
    )


def _valid_price() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "period": [0, 0, 1, 1],
            "brand": ["a", "b", "a", "b"],
            "region": ["national"] * 4,
            "price": [9.99, 7.49, 9.99, 7.49],
        }
    )


def _valid_macro() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "period": [0, 1, 0, 1],
            "macro_var": ["gdp", "gdp", "weather", "weather"],
            "value": [1.0, 1.01, 20.0, 21.5],
            "cadence": ["month", "month", "week", "week"],
        }
    )


def _valid_funnel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "period": [0, 0],
            "brand": ["a", "a"],
            "region": ["national", "national"],
            "state_var": ["awareness", "consideration"],
            "value": [0.45, 0.25],
            "n_panel": [500, 500],
        }
    )


# ---------------------------------------------------------------------------
# Accept valid fixtures
# ---------------------------------------------------------------------------


def test_spend_accepts_valid() -> None:
    SpendFrame.validate(_valid_spend())


def test_price_accepts_valid() -> None:
    PriceFrame.validate(_valid_price())


def test_macro_accepts_valid() -> None:
    MacroFrame.validate(_valid_macro())


def test_funnel_accepts_valid() -> None:
    FunnelTarget.validate(_valid_funnel())


def test_agent_accepts_valid() -> None:
    df = pd.DataFrame(
        {
            "agent_id": [0, 1, 2],
            "region": ["national"] * 3,
            "segment": ["y", "z", "y"],
        }
    )
    AgentFrame.validate(df)


def test_brand_sales_target() -> None:
    BrandSalesTarget.validate(
        pd.DataFrame(
            {
                "period": [0, 1],
                "brand": ["a", "a"],
                "region": ["national", "national"],
                "sales": [1000.0, 1100.0],
            }
        )
    )


def test_brand_share_target() -> None:
    BrandShareTarget.validate(
        pd.DataFrame(
            {
                "period": [0, 1],
                "brand": ["a", "a"],
                "region": ["national", "national"],
                "share": [0.22, 0.23],
            }
        )
    )


def test_switching_target() -> None:
    SwitchingTarget.validate(
        pd.DataFrame(
            {
                "period": [0, 0],
                "region": ["national", "national"],
                "brand_from": ["a", "a"],
                "brand_to": ["a", "b"],
                "n": [300, 50],
            }
        )
    )


# ---------------------------------------------------------------------------
# Reject malformed inputs
# ---------------------------------------------------------------------------


def test_spend_rejects_negative() -> None:
    bad = _valid_spend()
    bad.loc[0, "spend"] = -10.0
    with pytest.raises(pa_core.errors.SchemaError):
        SpendFrame.validate(bad)


def test_spend_rejects_duplicate_keys() -> None:
    bad = _valid_spend()
    bad.loc[4] = bad.loc[0]  # duplicate (period, brand, region, channel)
    with pytest.raises(pa_core.errors.SchemaError):
        SpendFrame.validate(bad)


def test_price_rejects_zero_price() -> None:
    bad = _valid_price()
    bad.loc[0, "price"] = 0.0
    with pytest.raises(pa_core.errors.SchemaError):
        PriceFrame.validate(bad)


def test_macro_rejects_unknown_cadence() -> None:
    bad = _valid_macro()
    bad.loc[0, "cadence"] = "decade"
    with pytest.raises(pa_core.errors.SchemaError):
        MacroFrame.validate(bad)


def test_funnel_rejects_zero_panel() -> None:
    bad = _valid_funnel()
    bad.loc[0, "n_panel"] = 0
    with pytest.raises(pa_core.errors.SchemaError):
        FunnelTarget.validate(bad)


def test_funnel_rejects_value_out_of_range() -> None:
    bad = _valid_funnel()
    bad.loc[0, "value"] = 1.5
    with pytest.raises(pa_core.errors.SchemaError):
        FunnelTarget.validate(bad)


def test_brand_share_rejects_out_of_range() -> None:
    bad = pd.DataFrame(
        {
            "period": [0],
            "brand": ["a"],
            "region": ["national"],
            "share": [1.5],
        }
    )
    with pytest.raises(pa_core.errors.SchemaError):
        BrandShareTarget.validate(bad)


# ---------------------------------------------------------------------------
# Parquet round-trip
# ---------------------------------------------------------------------------


def test_spend_parquet_roundtrip(tmp_path: "pytest.TempPathFactory") -> None:
    df = _valid_spend()
    path = tmp_path / "spend.parquet"  # type: ignore[attr-defined]
    SpendFrame.validate(df).to_parquet(path)
    loaded = pd.read_parquet(path)
    SpendFrame.validate(loaded)
    pd.testing.assert_frame_equal(df, loaded)
