"""Holdout splitters for validation (T4.5).

Three ways we hold out data for validation:

* **Time holdout** — last ``k`` periods not seen during fitting. Tests the
  model's forecast accuracy; the standard "train on 2022-2023, predict
  2024" split.
* **Geo holdout** — specific regions excluded from the fit. Tests
  cross-sectional transfer: does a model fit on NY, CA, TX predict well
  in a held-out FL?
* **Brand holdout** — specific brands excluded. Rare in practice because
  most ABMs are brand-specific; used mostly in research variants that
  share parameters across brands.

Each splitter returns a ``HoldoutSplit`` with boolean masks over periods /
regions / brands (C-ordered, matching ``KernelConfig`` ordering). Validators
consume the masks; nothing here knows about ``KernelOutput`` shape directly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from abm.kernel.types import KernelConfig

__all__ = [
    "HoldoutSplit",
    "brand_holdout",
    "geo_holdout",
    "time_holdout",
]


@dataclass(frozen=True)
class HoldoutSplit:
    """Boolean masks (True = in-sample for fit, False = held-out)."""

    name: str
    """Human label: 'time_last_4', 'geo_NY', etc."""
    period_mask: np.ndarray
    """Shape ``(T,)``. True for fit periods."""
    region_mask: np.ndarray
    """Shape ``(R,)``. True for fit regions."""
    brand_mask: np.ndarray
    """Shape ``(B,)``. True for fit brands."""

    def fit_cell_mask(self) -> np.ndarray:
        """Broadcast masks to ``(T, B, R)`` -- True where all three align."""
        out: np.ndarray = (
            self.period_mask[:, None, None]
            & self.brand_mask[None, :, None]
            & self.region_mask[None, None, :]
        )
        return out

    def holdout_cell_mask(self) -> np.ndarray:
        return ~self.fit_cell_mask()

    @property
    def n_fit(self) -> int:
        return int(self.fit_cell_mask().sum())

    @property
    def n_holdout(self) -> int:
        return int(self.holdout_cell_mask().sum())


def time_holdout(cfg: KernelConfig, *, n_holdout_periods: int) -> HoldoutSplit:
    """Hold out the last ``n_holdout_periods`` periods.

    This is the standard forecast-evaluation split: fit on periods
    ``[0, T - n_holdout)``, evaluate on ``[T - n_holdout, T)``.
    """
    if n_holdout_periods < 1 or n_holdout_periods >= cfg.horizon:
        raise ValueError(
            f"n_holdout_periods must be in [1, {cfg.horizon - 1}], got {n_holdout_periods}"
        )
    mask = np.ones(cfg.horizon, dtype=bool)
    mask[-n_holdout_periods:] = False
    return HoldoutSplit(
        name=f"time_last_{n_holdout_periods}",
        period_mask=mask,
        region_mask=np.ones(cfg.n_regions, dtype=bool),
        brand_mask=np.ones(cfg.n_brands, dtype=bool),
    )


def geo_holdout(cfg: KernelConfig, *, hold_out_regions: Sequence[str]) -> HoldoutSplit:
    """Hold out named regions.

    Raises if any name isn't in ``cfg.region_names``.
    """
    names = set(hold_out_regions)
    unknown = names - set(cfg.region_names)
    if unknown:
        raise ValueError(
            f"unknown regions in holdout: {sorted(unknown)}. "
            f"Known: {sorted(cfg.region_names)}"
        )
    mask = np.array([r not in names for r in cfg.region_names], dtype=bool)
    if not mask.any():
        raise ValueError("cannot hold out every region")
    return HoldoutSplit(
        name=f"geo_{'_'.join(sorted(names))}",
        period_mask=np.ones(cfg.horizon, dtype=bool),
        region_mask=mask,
        brand_mask=np.ones(cfg.n_brands, dtype=bool),
    )


def brand_holdout(cfg: KernelConfig, *, hold_out_brands: Sequence[str]) -> HoldoutSplit:
    """Hold out named brands."""
    names = set(hold_out_brands)
    unknown = names - set(cfg.brand_names)
    if unknown:
        raise ValueError(
            f"unknown brands in holdout: {sorted(unknown)}. "
            f"Known: {sorted(cfg.brand_names)}"
        )
    mask = np.array([b not in names for b in cfg.brand_names], dtype=bool)
    if not mask.any():
        raise ValueError("cannot hold out every brand")
    return HoldoutSplit(
        name=f"brand_{'_'.join(sorted(names))}",
        period_mask=np.ones(cfg.horizon, dtype=bool),
        region_mask=np.ones(cfg.n_regions, dtype=bool),
        brand_mask=mask,
    )
