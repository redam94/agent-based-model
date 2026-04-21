"""Literature-derived default priors (T3.21).

The defaults baked into :class:`abm.config.models.StateParamPriors` /
``ChoiceParamPriors`` / ``HierarchicalPriors`` cover the structural
scalars. This module supplies the channel-keyed :class:`MediaResponsePriors`
that the analyst's YAML usually overrides.

Provenance
----------
Values are informed heuristics for weekly media:

* **Adstock decay** ~ Beta(alpha=2, beta=3) → mean 0.4, mass between 0.15
  and 0.65. Empirically the Binet-Field and analytics-industry benchmarks
  for weekly carryover sit in this range for broadcast TV; digital is
  lighter, print heavier. Override per-channel in YAML for precision.
* **Hill shape kappa** ~ LogNormal(loc=0.4, scale=0.3) → median ~1.5, most
  mass in (1.0, 2.4). Consistent with the saturating-but-not-threshold
  shape that most MMM implementations converge on.
* **Hill half-saturation** ~ LogNormal(loc=0.0, scale=0.5) → median spend
  units of 1.0, 68% mass in (0.6, 1.6). Analysts should centre this on
  their observed median per-channel spend — defaults assume the spend
  tensor has been normalised.

These are *defaults*, not recommendations for a specific dataset. Every
production calibration should override them against channel-level priors
elicited from the brief or derived from historical MMM runs.
"""

from __future__ import annotations

from abm.config.models import (
    BetaPrior,
    ChoiceParamPriors,
    HierarchicalPriors,
    LogNormalPrior,
    MediaResponsePriors,
    ParameterPriors,
    Prior,
    StateParamPriors,
)

__all__ = [
    "literature_priors",
    "media_response_defaults",
]


def media_response_defaults(
    channel_names: tuple[str, ...],
) -> MediaResponsePriors:
    """Populate per-channel media-response priors with literature defaults.

    All channels get the same Beta / LogNormal baseline; analysts override
    per-channel in YAML. This is the one place where the default is
    constructed explicitly from ``channel_names`` rather than left empty
    and back-filled at sample time.
    """
    adstock: dict[str, Prior] = {
        ch: BetaPrior(alpha=2.0, beta=3.0) for ch in channel_names
    }
    shape: dict[str, Prior] = {
        ch: LogNormalPrior(loc=0.4, scale=0.3) for ch in channel_names
    }
    half_sat: dict[str, Prior] = {
        ch: LogNormalPrior(loc=0.0, scale=0.5) for ch in channel_names
    }
    return MediaResponsePriors(
        adstock_decay=adstock, hill_shape=shape, hill_half_sat=half_sat
    )


def literature_priors(channel_names: tuple[str, ...]) -> ParameterPriors:
    """Complete :class:`ParameterPriors` with literature defaults everywhere.

    Structural scalars inherit from :class:`StateParamPriors` /
    :class:`ChoiceParamPriors` / :class:`HierarchicalPriors` defaults; the
    media-response dicts are populated from :func:`media_response_defaults`.
    """
    return ParameterPriors(
        state=StateParamPriors(),
        choice=ChoiceParamPriors(),
        media_response=media_response_defaults(channel_names),
        hierarchical=HierarchicalPriors(),
    )
