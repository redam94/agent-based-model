"""Prior-predictive check (T3.22).

Draws ``n_draws`` parameter samples from the prior, runs the kernel forward
for each, stacks the resulting moment vectors, and checks whether every
observed moment falls inside the prior-predictive envelope. If the prior
cannot produce the observed data in *any* realisation, calibration is a
lie — the posterior will exit onto the prior's edge and the fit will look
tight for spurious reasons.

Exit criterion (from the plan): **fails fast if observed never inside
envelope**. This module implements that literally: a boolean pass flag
plus per-moment quantile diagnostics.

Design
------
* ``check_prior_predictive(priors, sim_fn, m_obs, ...)``
  * samples ``n_draws`` from the prior (using :func:`sample_params`)
  * runs the kernel for each and projects to moments
  * computes ``[q_lo, q_hi]`` quantile envelope per moment
  * ``passed = all(m_obs in envelope)`` per block
* Returns a structured :class:`PriorPredictiveReport` with the envelope,
  per-moment coverage flags, and a human-readable summary string.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from abm.calibration.priors.hierarchical import sample_params
from abm.config.models import ParameterPriors
from abm.kernel.types import KernelConfig, Params

__all__ = ["PriorPredictiveReport", "check_prior_predictive"]

SimFn = Callable[[Params], Float[Array, "M"]]


@dataclass(frozen=True)
class PriorPredictiveReport:
    n_draws: int
    quantile_low: float
    quantile_high: float
    envelope_lo: Float[Array, "M"]
    envelope_hi: Float[Array, "M"]
    in_envelope: Bool[Array, "M"]
    n_out: int
    passed: bool
    summary: str


def check_prior_predictive(
    priors: ParameterPriors,
    sim_fn: SimFn,
    m_obs: Float[Array, "M"],
    *,
    cfg: KernelConfig,
    key: PRNGKeyArray,
    n_draws: int = 200,
    quantile_low: float = 0.025,
    quantile_high: float = 0.975,
    presence: Bool[Array, "M"] | None = None,
) -> PriorPredictiveReport:
    """Run the prior-predictive check.

    ``presence`` is optional; when provided, only observed moments are
    checked. Out-of-envelope *unobserved* moments are silently ignored
    (they can't fail a fit they don't enter).

    Raises no exception on failure — the caller decides whether a failed
    pass blocks calibration. Typical policy: log as error, surface on the
    run's diagnostic card, require operator ack to proceed.
    """
    # Vectorise by sampling one at a time (sample_params already handles
    # the whole pytree) then stacking; JIT'd sim_fn inside.
    keys = jax.random.split(key, n_draws)
    moments: list[Float[Array, "M"]] = []
    for k_draw in keys:
        params = _single_draw(k_draw, cfg, priors)
        moments.append(sim_fn(params))
    stacked = jnp.stack(moments)  # (n_draws, M)
    lo = jnp.quantile(stacked, quantile_low, axis=0)
    hi = jnp.quantile(stacked, quantile_high, axis=0)

    in_env = (m_obs >= lo) & (m_obs <= hi)
    in_env_relevant = in_env | ~presence if presence is not None else in_env
    n_out = int((~in_env_relevant).sum())
    passed = n_out == 0

    if passed:
        summary = (
            f"Prior-predictive check PASSED: all {m_obs.shape[0]} moments "
            f"inside the {quantile_low:.0%}-{quantile_high:.0%} envelope "
            f"across {n_draws} prior draws."
        )
    else:
        summary = (
            f"Prior-predictive check FAILED: {n_out} moments fall outside "
            f"the {quantile_low:.0%}-{quantile_high:.0%} envelope. The prior "
            "cannot reach the observed data — calibration will be biased. "
            "Widen priors on the affected blocks before proceeding."
        )

    return PriorPredictiveReport(
        n_draws=n_draws,
        quantile_low=quantile_low,
        quantile_high=quantile_high,
        envelope_lo=lo,
        envelope_hi=hi,
        in_envelope=in_env,
        n_out=n_out,
        passed=passed,
        summary=summary,
    )


def _single_draw(
    key: PRNGKeyArray, cfg: KernelConfig, priors: ParameterPriors
) -> Params:
    """One prior draw via :func:`sample_params`."""
    samples = sample_params(key, cfg, priors, n_samples=1)
    # sample_params returns a batched Params; take index 0
    result: Params = jax.tree_util.tree_map(lambda x: x[0], samples)
    return result
