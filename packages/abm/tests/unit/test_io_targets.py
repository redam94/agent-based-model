"""Tests for target-frame loaders with n_panel diagnostics."""

from __future__ import annotations

import pandas as pd
import pytest
from abm.io.targets import (
    DEFAULT_ASSUMED_N_PANEL,
    load_brand_share_target,
    load_funnel_target,
)


def _funnel_rows(*, with_n_panel: bool) -> pd.DataFrame:
    cols = {
        "period": [0, 0, 1, 1],
        "brand": ["a", "b", "a", "b"],
        "region": ["national"] * 4,
        "state_var": ["awareness"] * 4,
        "value": [0.3, 0.2, 0.35, 0.22],
    }
    if with_n_panel:
        cols["n_panel"] = [1200, 1200, 1300, 1300]
    return pd.DataFrame(cols)


def _share_rows(*, with_n_panel: bool) -> pd.DataFrame:
    cols = {
        "period": [0, 0, 1, 1],
        "brand": ["a", "b", "a", "b"],
        "region": ["national"] * 4,
        "share": [0.4, 0.3, 0.38, 0.32],
    }
    if with_n_panel:
        cols["n_panel"] = [800, 800, 800, 800]
    return pd.DataFrame(cols)


class TestFunnelLoader:
    def test_n_panel_present_no_diagnostics(self) -> None:
        df, diag = load_funnel_target(_funnel_rows(with_n_panel=True))
        assert diag == []
        assert "n_panel" in df.columns
        assert df["n_panel"].tolist() == [1200, 1200, 1300, 1300]

    def test_n_panel_missing_filled_with_warning(self) -> None:
        df, diag = load_funnel_target(_funnel_rows(with_n_panel=False))
        assert len(diag) == 1
        assert diag[0].severity == "warning"
        assert diag[0].code == "n_panel_assumed"
        assert diag[0].frame == "FunnelTarget"
        assert (df["n_panel"] == DEFAULT_ASSUMED_N_PANEL).all()

    def test_custom_default_flows_through(self) -> None:
        df, diag = load_funnel_target(
            _funnel_rows(with_n_panel=False), default_n_panel=2000
        )
        assert diag[0].code == "n_panel_assumed"
        assert (df["n_panel"] == 2000).all()
        assert "2000" in diag[0].message


class TestBrandShareLoader:
    def test_n_panel_present_no_diagnostics(self) -> None:
        df, diag = load_brand_share_target(_share_rows(with_n_panel=True))
        assert diag == []
        assert "n_panel" in df.columns

    def test_scanner_semantics_info_only_no_fill(self) -> None:
        df, diag = load_brand_share_target(_share_rows(with_n_panel=False))
        assert len(diag) == 1
        assert diag[0].severity == "info"
        assert diag[0].code == "n_panel_absent_scanner_semantics"
        assert "n_panel" not in df.columns

    def test_opt_in_survey_semantics_fills_default(self) -> None:
        df, diag = load_brand_share_target(
            _share_rows(with_n_panel=False), default_n_panel=1500
        )
        assert diag[0].code == "n_panel_assumed"
        assert diag[0].severity == "warning"
        assert (df["n_panel"] == 1500).all()


def test_invalid_row_still_raises_after_fill() -> None:
    # value out of [0, 1] should still fail pandera validation
    df = _funnel_rows(with_n_panel=False)
    df.loc[0, "value"] = 1.5
    with pytest.raises(Exception):
        load_funnel_target(df)
