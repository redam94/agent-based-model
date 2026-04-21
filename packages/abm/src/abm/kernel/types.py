"""Kernel types: KernelConfig, KernelInputs, Params, KernelOutput.

Design commitments (locked at T1.1; changing these churns every downstream module):

* **Per-agent state in the scan carry.** ``(A, C, P) ∈ Float[Array, "N"]`` inside
  ``jax.lax.scan``; aggregated to segment at observation time for ``KernelOutput``.
  This is what makes the model agent-based rather than a thin per-segment ODE.
* **Shape-stable degenerate axes.** When the dataset is national-only we still
  carry ``R=1``, similarly ``P=1`` for single-product, etc. No squeezing — the
  JIT cache is keyed on shape, and squeezing causes unnecessary recompiles.
* **MediaResponseParams shape ``[B K]`` always.** Brand-level adstock / Hill
  curves are the default; hierarchical priors tie brands when ``B > 1`` and
  collapse trivially when ``B == 1``. Refactoring ``K -> B K`` later is painful.
* **Static fields** (``eqx.field(static=True)``) for everything that changes the
  JIT cache key: horizon, axis sizes, names, the ``time_step`` tag.
* **Dynamic fields** (JAX arrays) for everything autodiff and ``vmap`` touch.
"""

from __future__ import annotations

from typing import Literal

import equinox as eqx
from jaxtyping import Array, Float, Int, PRNGKeyArray

TimeStep = Literal["week", "month"]


# ---------------------------------------------------------------------------
# Configuration (static; fixes the JIT cache)
# ---------------------------------------------------------------------------


class KernelConfig(eqx.Module):
    """Static configuration: axis sizes, names, time resolution.

    All fields are static so changing any of them triggers a fresh JIT
    compilation — which is what we want, because the shapes downstream all
    depend on these.
    """

    horizon: int = eqx.field(static=True)
    time_step: TimeStep = eqx.field(static=True)

    n_brands: int = eqx.field(static=True)
    n_regions: int = eqx.field(static=True)
    n_products: int = eqx.field(static=True)
    n_channels: int = eqx.field(static=True)
    n_agents: int = eqx.field(static=True)
    n_macro: int = eqx.field(static=True)

    # Names carried for IO / provenance; do not enter the kernel math.
    brand_names: tuple[str, ...] = eqx.field(static=True)
    region_names: tuple[str, ...] = eqx.field(static=True)
    product_names: tuple[str, ...] = eqx.field(static=True)
    channel_names: tuple[str, ...] = eqx.field(static=True)


# ---------------------------------------------------------------------------
# Inputs (data; JAX arrays + agent assignment indices)
# ---------------------------------------------------------------------------


class KernelInputs(eqx.Module):
    """Tabular / tensor data that enters the kernel.

    Analyst configuration (frequency caps, channel priors, segment modifiers)
    does NOT live here — it lives in :mod:`abm.config` pydantic models and is
    either materialised into these arrays by the adapter in T1.5 or passed
    separately to the calibration layer.
    """

    # Per-period market inputs ------------------------------------------------
    media_spend: Float[Array, "T B R K"]
    """Gross spend per (period, brand, region, channel) in currency units."""

    pricing: Float[Array, "T B R"]
    """Unit price per (period, brand, region)."""

    external_factors: Float[Array, "T M"]
    """Macro covariates (GDP, weather, category demand). Shape-stable: M >= 1."""

    # Per-agent assignment ----------------------------------------------------
    agent_region_idx: Int[Array, "N"]
    """Region each agent belongs to (in ``[0, n_regions)``)."""

    agent_segment_idx: Int[Array, "N"]
    """Demographic / psychographic segment id for each agent."""

    agent_channel_prefs: Float[Array, "N K"]
    """Per-agent channel exposure weights. Rows need not sum to 1."""

    agent_brand_affinity: Float[Array, "N B"]
    """Per-agent initial brand affinity (seeds initial ``A``)."""


# ---------------------------------------------------------------------------
# Parameters (learnable; autodiff traverses these)
# ---------------------------------------------------------------------------


class StateParams(eqx.Module):
    """Scalar recurrence parameters for the default ``(A, C, P)`` state space.

    Simplified relative to the legacy 5-state ``(A, C, P, F, L)`` form: fatigue
    is a soft saturation on exposure (inside :class:`MediaResponseParams`) and
    loyalty is folded into purchase gain. Variant R1 (kernel/variants/) adds
    F and L as standalone states for research comparisons.
    """

    awareness_decay: Float[Array, ""]          # in (0, 1); how much A persists week-to-week
    consideration_gain: Float[Array, ""]       # how strongly A feeds into C
    purchase_gain: Float[Array, ""]            # how strongly C feeds into P
    fatigue_saturation: Float[Array, ""]       # soft-saturation logistic steepness on exposure


class ChoiceParams(eqx.Module):
    """Multinomial logit choice parameters."""

    mnl_scale: Float[Array, ""]
    """Temperature on the MNL softmax; larger = more deterministic choice."""

    outside_option_intercept: Float[Array, ""]
    """Utility of the outside option (no purchase) relative to mean brand utility."""


class MediaResponseParams(eqx.Module):
    """Per-brand, per-channel adstock + Hill response curve.

    Shape is ``[B K]`` even when ``B == 1`` — hierarchical priors (T1.12) tie
    brands together; when ``B == 1`` the pooling is a no-op. This is the single
    most load-bearing block for spend-shift counterfactuals and lives here, not
    hidden inside exposure/choice, so FIM and profile-SMM curves can target it.
    """

    adstock_decay: Float[Array, "B K"]
    """Geometric adstock decay per (brand, channel). Constrained to [0, 1) in priors."""

    hill_shape: Float[Array, "B K"]
    """Hill curve shape parameter κ per (brand, channel)."""

    hill_half_sat: Float[Array, "B K"]
    """Spend at which response hits 50% of asymptote, per (brand, channel)."""


class HierarchicalParams(eqx.Module):
    """Partial-pooling offsets across brand x region.

    Kept minimal at T1.1: only the purchase-gain offsets (the most load-bearing
    quantity for media planning). Additional offsets per state-param or per
    choice-param can be added without refactoring downstream consumers, because
    everything here is a named field on an ``eqx.Module`` pytree.
    """

    purchase_gain_brand_offset: Float[Array, "B"]
    purchase_gain_region_offset: Float[Array, "R"]

    purchase_gain_brand_pool_sd: Float[Array, ""]
    purchase_gain_region_pool_sd: Float[Array, ""]


class Params(eqx.Module):
    """Full parameter pytree consumed by the kernel.

    ``jax.grad(loss_fn)(params)`` walks this whole tree automatically — which
    is why every field is a ``jax.Array`` and ``equinox.Module`` (pytree) all
    the way down. No Python floats, no numpy arrays.
    """

    state: StateParams
    choice: ChoiceParams
    media_response: MediaResponseParams
    hierarchical: HierarchicalParams
    macro_kappa: Float[Array, "M"]


# ---------------------------------------------------------------------------
# Output (observation-layer contract; SMM / HM / SBI compute moments on this)
# ---------------------------------------------------------------------------


class KernelOutput(eqx.Module):
    """Kernel outputs, segment-level (agents collapsed).

    The observation layer (``abm.observation``) and calibration loss functions
    only see this. Any new moment the user wants to calibrate on must be a
    deterministic function of these arrays.
    """

    brand_sales: Float[Array, "T B R"]
    """Unit sales per (period, brand, region)."""

    share: Float[Array, "T B R"]
    """Brand share of market in (period, region); sums to <= 1 along B axis (remainder = outside)."""

    awareness_segment: Float[Array, "T B R"]
    """Mean awareness per (period, brand, region), averaged over agents in that region."""

    consideration_segment: Float[Array, "T B R"]
    """Mean consideration per (period, brand, region)."""

    purchase_intent_segment: Float[Array, "T B R"]
    """Mean purchase intent per (period, brand, region)."""

    exposure_adstocked: Float[Array, "T B R K"]
    """Post-adstock, post-Hill effective exposure per (period, brand, region, channel)."""


# ---------------------------------------------------------------------------
# Ancillary types
# ---------------------------------------------------------------------------


class ProgressEvent(eqx.Module):
    """Emitted by the kernel at period boundaries (outside the scan)."""

    period: int = eqx.field(static=True)
    phase: str = eqx.field(static=True)
    loss: Float[Array, ""] | None


# PRNG key used for per-period, per-agent, per-draw-kind randomness. Split by
# the kernel at each scan step; no global JAX PRNG state.
CRNKey = PRNGKeyArray
