"""Moment-level screens on the Jacobian: sensitivity (T3.14), redundancy
prune (T3.16), Hansen J-test (T3.17).

All three run on an already-computed Jacobian ``J`` (shape ``(M, D)``) plus
moment-noise estimates ``sigma_moments`` (shape ``(M,)``). The noise column
is what makes "sensitivity" and "redundancy" physically meaningful: raw
Jacobian magnitudes are in moment units, and comparing them without dividing
out noise is apples-to-oranges across blocks.

Hansen J-test (T3.17)
---------------------
At the efficient-weight optimum, ``n * g^T W g`` is asymptotically
chi-squared with ``dim(m) - dim(theta)`` degrees of freedom under the null
that the model is correctly specified. **Report, do not gate** — structural
ABMs at realistic sample size nearly always reject, and using it as a pass
/ fail would suppress useful models. The p-value is informative context for
the equifinality card, not a hard criterion.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import lgamma

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float

__all__ = [
    "HansenJReport",
    "MomentSensitivityReport",
    "RedundancyReport",
    "hansen_j_report",
    "moment_sensitivity_report",
    "redundancy_prune_report",
]


# ---------------------------------------------------------------------------
# T3.14: Moment sensitivity screen
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MomentSensitivityReport:
    signal: Float[Array, "M"]
    """``max_d |J[m, d]| / sigma[m]`` — a signal-to-noise per moment."""
    keep_mask: Bool[Array, "M"]
    n_dropped: int
    threshold: float


def moment_sensitivity_report(
    J: Float[Array, "M D"],
    sigma_moments: Float[Array, "M"],
    *,
    threshold: float = 0.1,
) -> MomentSensitivityReport:
    """Drop moments whose most-sensitive parameter still can't move them by
    more than ``threshold`` moment-standard-deviations per unit parameter
    change. These moments contribute noise without information.
    """
    signal = jnp.max(jnp.abs(J), axis=1) / jnp.clip(sigma_moments, 1e-12)
    keep = signal >= threshold
    return MomentSensitivityReport(
        signal=signal,
        keep_mask=keep,
        n_dropped=int((~keep).sum()),
        threshold=threshold,
    )


# ---------------------------------------------------------------------------
# T3.16: Redundancy prune
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RedundancyReport:
    keep_mask: Bool[Array, "M"]
    cosine: Float[Array, "M M"]
    """Pairwise cosine similarity of noise-normalised Jacobian rows."""
    n_dropped: int
    cosine_threshold: float


def redundancy_prune_report(
    J: Float[Array, "M D"],
    sigma_moments: Float[Array, "M"],
    *,
    cosine_threshold: float = 0.95,
) -> RedundancyReport:
    """Greedy prune of moments whose noise-normalised Jacobian rows are
    near-colinear (``|cos| > threshold``).

    Highest-SNR moment in each cluster is kept; the rest are dropped. This
    collapses e.g. funnel awareness and brand sales when they respond to
    the same underlying latent and carry no independent information.
    """
    normed = J / jnp.clip(sigma_moments, 1e-12)[:, None]
    norms = jnp.linalg.norm(normed, axis=1, keepdims=True)
    unit = normed / jnp.clip(norms, 1e-12)
    cosine = unit @ unit.T
    signal = jnp.max(jnp.abs(J), axis=1) / jnp.clip(sigma_moments, 1e-12)

    cos_np = np.asarray(cosine)
    signal_np = np.asarray(signal)
    M = J.shape[0]
    keep = np.ones(M, dtype=bool)
    order = np.argsort(-signal_np)
    for i in order:
        if not keep[i]:
            continue
        for j in range(M):
            if j == i or not keep[j]:
                continue
            if abs(float(cos_np[i, j])) > cosine_threshold:
                keep[j] = False
    return RedundancyReport(
        keep_mask=jnp.asarray(keep),
        cosine=cosine,
        n_dropped=int((~keep).sum()),
        cosine_threshold=cosine_threshold,
    )


# ---------------------------------------------------------------------------
# T3.17: Hansen J-test (report-only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HansenJReport:
    statistic: float
    """``n * g^T W g`` at the optimum."""
    dof: int
    """``dim(m) - dim(theta)``; may be <= 0 when M <= D (no test available)."""
    p_value: float | None
    """Chi-squared survival prob; ``None`` if ``dof <= 0``."""
    note: str


def hansen_j_report(
    g_at_theta: Float[Array, "M"],
    weight: Float[Array, "M"] | Float[Array, "M M"],
    n_effective: int,
    d_theta: int,
) -> HansenJReport:
    """Compute the Hansen over-identification test at the SMM optimum.

    Parameters
    ----------
    g_at_theta
        Residual vector ``m_sim(theta_hat) - m_obs`` at the point estimate.
    weight
        Diagonal or full weight matrix (ideally the efficient W from the
        second stage, otherwise the statistic is not chi-squared).
    n_effective
        Effective sample size — for time-series blocks this is typically
        the number of distinct time windows, not ``M``.
    d_theta
        Unconstrained parameter count (``space.dim``).
    """
    if weight.ndim == 1:
        quad = float(jnp.sum(weight * g_at_theta * g_at_theta))
    else:
        quad = float(g_at_theta @ (weight @ g_at_theta))
    stat = n_effective * quad
    dof = int(g_at_theta.shape[0] - d_theta)
    if dof <= 0:
        return HansenJReport(
            statistic=stat,
            dof=dof,
            p_value=None,
            note="Under-identified: M <= D, Hansen J not defined.",
        )
    # Survival function of chi2(dof) at stat, computed without scipy:
    # P(X > x) = Q(dof/2, x/2) (upper regularised gamma).
    # Use a simple series; for a report-only statistic, modest precision
    # beats pulling scipy into the calibration hot path.

    def _chi2_sf(x: float, k: int) -> float:
        if x <= 0:
            return 1.0
        # Iterative regularized upper incomplete gamma via continued fraction.
        # Implementation follows Numerical Recipes gcf — good for x > k.
        a = k / 2
        xh = x / 2
        if xh < a + 1:
            # Use series for regularised lower, then 1 - it
            term = 1.0 / a
            total = term
            ap = a
            for _ in range(200):
                ap += 1.0
                term *= xh / ap
                total += term
                if abs(term) < abs(total) * 1e-12:
                    break
            return float(max(0.0, 1.0 - total * np.exp(-xh + a * np.log(xh) - lgamma(a))))
        # Continued fraction for upper
        b = xh + 1.0 - a
        c = 1e30
        d = 1.0 / b
        h = d
        for i in range(1, 201):
            an = -i * (i - a)
            b += 2.0
            d = an * d + b
            if abs(d) < 1e-30:
                d = 1e-30
            c = b + an / c
            if abs(c) < 1e-30:
                c = 1e-30
            d = 1.0 / d
            delta_ = d * c
            h *= delta_
            if abs(delta_ - 1.0) < 1e-12:
                break
        return float(max(0.0, h * np.exp(-xh + a * np.log(xh) - lgamma(a))))

    p = float(_chi2_sf(stat, dof))
    return HansenJReport(
        statistic=stat,
        dof=dof,
        p_value=p,
        note=(
            "Report-only. Structural ABMs at realistic n frequently reject; "
            "use the p-value as context alongside the equifinality card, "
            "not as a pass/fail gate."
        ),
    )
