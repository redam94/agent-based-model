"""Panel post-stratification weights (T3.9).

Survey panels are rarely population-representative: urban over-sampling, age
skew, gender imbalance. When the calibration feeds survey moments (funnel
frames with ``n_panel``) back into SMM / SBI, unweighted aggregation
inherits the panel's sampling bias.

``panel_weights.csv`` carries per-respondent (or per-cell) weights that
re-balance the panel to a target population. This module validates and
applies them:

    agent_id, weight        <-- per-respondent format
    or
    region, segment, weight  <-- per-cell format (coarser, more common)

Downstream
----------
The weighted mean of a binary state ``y`` over respondents i is
``sum_i w_i y_i / sum_i w_i``. We expose :func:`apply_panel_weights` as a
pure aggregation helper; the SMM weight matrix still uses
``n_panel / (p (1 - p))`` on the *weighted* proportion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series

__all__ = [
    "PanelWeightsCell",
    "PanelWeightsPerAgent",
    "apply_panel_weights_to_funnel",
    "weighted_proportion",
]


class PanelWeightsPerAgent(pa.DataFrameModel):
    """Per-respondent post-stratification weights.

    The weight re-scales each respondent's contribution so that aggregate
    estimates match a target population distribution.
    """

    agent_id: Series[int] = pa.Field(ge=0, unique=True)
    weight: Series[float] = pa.Field(gt=0.0)

    class Config:
        strict = True
        coerce = True


class PanelWeightsCell(pa.DataFrameModel):
    """Cell-level post-stratification weights.

    Coarser than per-respondent — one weight per (region, segment) cell.
    Mostly used when the panel provider releases demographics but not
    individual weights.
    """

    region: Series[str]
    segment: Series[str]
    weight: Series[float] = pa.Field(gt=0.0)

    class Config:
        strict = True
        coerce = True
        unique: ClassVar = ["region", "segment"]


@dataclass(frozen=True)
class WeightedProportion:
    """Output of :func:`weighted_proportion`."""

    weighted_p: float
    effective_n: float
    """Effective sample size: (sum w)^2 / sum w^2 (Kish's formula)."""
    raw_p: float


def weighted_proportion(
    y: np.ndarray, weights: np.ndarray
) -> WeightedProportion:
    """Weighted mean of a 0/1 indicator with Kish's effective-n.

    Effective-n matters: post-stratification *never* increases information,
    and the downstream analytic SMM weight ``n_eff / (p (1 - p))`` should
    use the effective n, not the raw count, or it overstates precision.
    """
    y = np.asarray(y, dtype=float)
    w = np.asarray(weights, dtype=float)
    if y.shape != w.shape:
        raise ValueError(f"y and weights shape mismatch: {y.shape} vs {w.shape}")
    sw = float(w.sum())
    sw2 = float((w * w).sum())
    if sw <= 0 or sw2 <= 0:
        raise ValueError("weights must be positive")
    n_eff = sw * sw / sw2
    return WeightedProportion(
        weighted_p=float((w * y).sum() / sw),
        effective_n=n_eff,
        raw_p=float(y.mean()),
    )


def apply_panel_weights_to_funnel(
    funnel: pd.DataFrame,
    weights: pd.DataFrame,
) -> pd.DataFrame:
    """Adjust a :class:`FunnelTarget`-shaped frame with cell-level weights.

    Joins on ``(region, segment)``. When ``segment`` isn't a column of
    ``funnel`` (most target frames aren't segment-specific), falls back to
    a region-only join by aggregating weights over segments.

    The returned frame has the same shape as ``funnel`` plus an adjusted
    ``n_panel`` column equal to the effective sample size.
    """
    PanelWeightsCell.validate(weights)
    w = weights.copy()
    if "segment" in funnel.columns:
        merged = funnel.merge(w, on=["region", "segment"], how="left")
        return merged

    # Region-only: collapse segments, compute Kish efficiency per region
    # (``n_eff / n_cells`` in [0, 1]), scale ``n_panel`` by it.
    counts = w.groupby("region", as_index=False).size().rename(columns={"size": "n_cells"})
    sums = (
        w.assign(w2=w["weight"] * w["weight"])
        .groupby("region", as_index=False)
        .agg(sum_w=("weight", "sum"), sum_w2=("w2", "sum"))
    )
    agg = sums.merge(counts, on="region")
    agg["eff_factor"] = (agg["sum_w"] ** 2) / (
        np.clip(agg["sum_w2"], 1e-12, None) * agg["n_cells"]
    )
    merged = funnel.merge(agg[["region", "eff_factor"]], on="region", how="left")
    merged["n_panel"] = (merged["n_panel"] * merged["eff_factor"]).astype(int)
    return merged.drop(columns=["eff_factor"])
