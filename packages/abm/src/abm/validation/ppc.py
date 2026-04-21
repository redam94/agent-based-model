"""Posterior-predictive check generator (T4.6).

Draws structural parameters from the SBI posterior, runs the simulator at
each draw, and tests whether the observed moments sit inside the
predictive envelope. This is the *posterior* analogue of the prior-
predictive check in T3.22 -- after fitting, the model should still be
able to produce data that looks like what was observed.

Outputs
-------
* :class:`ValidationReport` with per-block coverage metrics.
* ``diagnostics/ppc.json`` written via :func:`write_report_json`.

**Scope call.** Plotting (PNG) is out of scope for this session -- the
frontend will render from JSON. Exit criterion in the plan calls for
"PNG + JSON summaries"; we ship JSON here, plotting moves to the
frontend or a later follow-up.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np

from abm.calibration.smm.param_space import ParamSpace
from abm.kernel.types import Params
from abm.observation.moments import Moments
from abm.validation.report import ValidationReport

__all__ = ["posterior_predictive_check"]

SimFn = Callable[[Params], Moments]


def posterior_predictive_check(
    posterior_samples_flat: np.ndarray,
    sim_fn: SimFn,
    space: ParamSpace,
    m_obs: Moments,
    *,
    presence: np.ndarray | None = None,
    quantile_low: float = 0.025,
    quantile_high: float = 0.975,
    max_samples: int = 100,
    fail_threshold: float = 0.05,
) -> ValidationReport:
    """Posterior-predictive check using flat-space posterior samples.

    Parameters
    ----------
    posterior_samples_flat
        Posterior samples in unconstrained flat space, shape ``(S, D)``.
        Use :func:`abm.calibration.sbi.slice_posterior_to_pytree` outputs
        if you already have them as a pytree -- this function re-flattens.
    sim_fn
        ``Params -> Moments`` (typically the kernel + projection pipeline).
    space
        The :class:`ParamSpace` used to train the posterior.
    m_obs
        Observed moments, aligned with what ``sim_fn`` returns.
    presence
        Optional ``(M,)`` mask -- only moments where ``presence[m]`` is
        True count toward the pass / fail.
    max_samples
        Cap on the number of posterior draws used; trades tightness of the
        envelope for runtime. ``100`` is a reasonable default when each
        sim_fn call is expensive.
    fail_threshold
        Report fails when the fraction of observed moments outside the
        ``[quantile_low, quantile_high]`` envelope exceeds this. 0.05
        matches the 95% envelope under a well-calibrated posterior.

    Returns
    -------
    :class:`ValidationReport` with per-block and aggregate metrics.
    """
    flat = np.asarray(posterior_samples_flat)
    if flat.ndim != 2:
        raise ValueError(f"posterior_samples_flat must be (S, D), got {flat.shape}")
    n = min(flat.shape[0], max_samples)
    chosen = flat[:n]

    # Simulate at each posterior draw.
    sim_stacked: list[np.ndarray] = []
    for row in chosen:
        params = space.from_unconstrained(jnp.asarray(row))
        moments = sim_fn(params)
        sim_stacked.append(np.asarray(moments.values))
    stacked = np.stack(sim_stacked, axis=0)  # (n, M)

    lo = np.quantile(stacked, quantile_low, axis=0)
    hi = np.quantile(stacked, quantile_high, axis=0)
    obs_vals = np.asarray(m_obs.values)
    in_env = (obs_vals >= lo) & (obs_vals <= hi)
    mask = np.asarray(presence) if presence is not None else np.ones_like(in_env, dtype=bool)
    relevant = in_env | ~mask
    n_relevant = int(mask.sum())
    n_out = int((~relevant).sum())
    frac_out = n_out / max(n_relevant, 1)
    passed = frac_out <= fail_threshold

    # Per-block metrics
    blocks: dict[str, dict[str, Any]] = {}
    for name, start, stop in m_obs.block_spec:
        block_slice = slice(start, stop)
        block_in = in_env[block_slice]
        block_mask = mask[block_slice]
        bn = int(block_mask.sum())
        bout = int(((~block_in) & block_mask).sum())
        blocks[name] = {
            "n_observed": bn,
            "n_out_of_envelope": bout,
            "fraction_out": bout / max(bn, 1),
        }

    summary = (
        f"{n_out}/{n_relevant} observed moments outside "
        f"{quantile_low:.0%}-{quantile_high:.0%} PPC envelope "
        f"(fail threshold {fail_threshold:.0%})."
    )
    return ValidationReport(
        check_name="ppc",
        passed=bool(passed),
        summary=summary,
        metrics={
            "n_samples_used": int(n),
            "n_moments_observed": n_relevant,
            "n_out_of_envelope": n_out,
            "fraction_out": frac_out,
            "quantile_low": quantile_low,
            "quantile_high": quantile_high,
            "fail_threshold": fail_threshold,
        },
        blocks=blocks,
    )
