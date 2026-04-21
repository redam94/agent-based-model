"""Target-frame loaders with diagnostics.

Survey targets carry a panel size ``n_panel`` used by the SMM inverse-variance
weight ``w = n / [p(1-p)]``. Scanner-derived shares do not. We let ``n_panel``
be optional in the pandera schema and fill a conservative default at load
time, returning a structured diagnostic so the UI / calibration report can
flag that variance was assumed rather than measured.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from abm.io.schemas import BrandShareTarget, FunnelTarget

Severity = Literal["info", "warning", "error"]
# Default assumed panel size when n_panel absent. Deliberately conservative —
# implies larger variance, looser SMM weight than a real survey would justify.
DEFAULT_ASSUMED_N_PANEL = 500


@dataclass(frozen=True)
class TargetDiagnostic:
    """Structured note from target loading; attached to the calibration report."""

    severity: Severity
    frame: str
    code: str
    message: str


def load_funnel_target(
    df: pd.DataFrame,
    *,
    default_n_panel: int = DEFAULT_ASSUMED_N_PANEL,
) -> tuple[pd.DataFrame, list[TargetDiagnostic]]:
    """Validate a funnel target frame and fill ``n_panel`` if missing.

    Returns the validated DataFrame plus a list of diagnostics. The frame
    always has an integer ``n_panel`` column on return.
    """
    diagnostics: list[TargetDiagnostic] = []
    if "n_panel" not in df.columns:
        df = df.assign(n_panel=default_n_panel)
        diagnostics.append(
            TargetDiagnostic(
                severity="warning",
                frame="FunnelTarget",
                code="n_panel_assumed",
                message=(
                    f"n_panel not provided; assuming {default_n_panel} for all rows. "
                    "SMM variance weights and SBI likelihoods will be looser than "
                    "a real survey panel would imply."
                ),
            )
        )
    validated = FunnelTarget.validate(df)
    return validated, diagnostics


def load_brand_share_target(
    df: pd.DataFrame,
    *,
    default_n_panel: int | None = None,
) -> tuple[pd.DataFrame, list[TargetDiagnostic]]:
    """Validate a brand-share target frame; fill ``n_panel`` only if requested.

    ``default_n_panel=None`` (the default) treats missing ``n_panel`` as
    scanner data — the column stays absent and the SMM layer falls back to
    a block-bootstrap variance estimate. Supplying an int activates
    survey-panel semantics with the given default, matching the
    :func:`load_funnel_target` behaviour.
    """
    diagnostics: list[TargetDiagnostic] = []
    has_n_panel = "n_panel" in df.columns
    if not has_n_panel:
        if default_n_panel is None:
            diagnostics.append(
                TargetDiagnostic(
                    severity="info",
                    frame="BrandShareTarget",
                    code="n_panel_absent_scanner_semantics",
                    message=(
                        "n_panel not provided and no default supplied; treating "
                        "shares as scanner-derived. SMM will use block-bootstrap "
                        "variance rather than the survey analytic weight."
                    ),
                )
            )
        else:
            df = df.assign(n_panel=default_n_panel)
            diagnostics.append(
                TargetDiagnostic(
                    severity="warning",
                    frame="BrandShareTarget",
                    code="n_panel_assumed",
                    message=(
                        f"n_panel not provided; assuming {default_n_panel} for all "
                        "rows. SMM variance weights will be looser than a real "
                        "survey panel would imply."
                    ),
                )
            )
    validated = BrandShareTarget.validate(df)
    return validated, diagnostics


__all__ = [
    "DEFAULT_ASSUMED_N_PANEL",
    "TargetDiagnostic",
    "load_brand_share_target",
    "load_funnel_target",
]
