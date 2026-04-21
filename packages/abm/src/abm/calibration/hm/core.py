"""History matching core (T3.23): implausibility + NROY retention.

Implausibility
--------------
For a moment ``m_k`` with observed value ``m_obs_k``, simulator mean
``E_sim_k(theta)``, and decomposed variance budget ``Var_obs_k`` (observation
noise), ``Var_sim_k(theta)`` (Monte Carlo / CRN noise), and
``Var_disc_k`` (model discrepancy), the implausibility at ``theta`` is::

    I_k(theta) = |m_obs_k - E_sim_k(theta)| / sqrt(Var_obs_k + Var_sim_k + Var_disc_k)

``I(theta) = max_k I_k(theta)`` aggregates across moments. Points with
``I(theta) > 3`` are Not Ruled Out Yet (NROY is the *complement* — we keep
``I <= 3``). The factor 3 is the Pukelsheim "3-sigma" convention.

NROY set
--------
Each wave draws candidate ``theta`` from the previous NROY (or from the
prior on wave 1), simulates, computes implausibility, and retains the
sub-sample below threshold. That set is written to parquet and fed to the
next wave's proposal — optionally via a GP emulator (:mod:`emulator`)
when the simulator is too expensive to query densely.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float

__all__ = [
    "VarianceBudget",
    "WaveResult",
    "implausibility",
    "retain_nroy",
]


@dataclass(frozen=True)
class VarianceBudget:
    """Per-moment variance decomposition for the implausibility denominator."""

    var_obs: Float[Array, "M"]
    """Observation noise (panel sampling, measurement)."""
    var_sim: Float[Array, "M"]
    """Monte Carlo noise at the (theta, key) pair; 0 with CRN held constant and K=1."""
    var_disc: Float[Array, "M"]
    """Model discrepancy: what the modeller claims about how wrong the model is,
    even at the best theta. Usually the largest term; do not default to zero."""

    @property
    def total(self) -> Float[Array, "M"]:
        return self.var_obs + self.var_sim + self.var_disc


def implausibility(
    m_sim: Float[Array, "N M"],
    m_obs: Float[Array, "M"],
    budget: VarianceBudget,
) -> Float[Array, "N"]:
    """Per-candidate aggregated implausibility.

    ``m_sim`` holds N candidate simulations stacked row-wise. Returns
    ``I(theta) = max_k |m_obs[k] - m_sim[n,k]| / sqrt(budget.total[k])`` for
    each candidate.
    """
    denom = jnp.sqrt(jnp.clip(budget.total, 1e-12))
    per_moment = jnp.abs(m_obs[None, :] - m_sim) / denom[None, :]
    return jnp.asarray(jnp.max(per_moment, axis=1))


def retain_nroy(
    implaus: Float[Array, "N"],
    *,
    threshold: float = 3.0,
) -> Bool[Array, "N"]:
    """Boolean mask of candidates with ``I <= threshold``."""
    return implaus <= threshold


@dataclass(frozen=True)
class WaveResult:
    """One wave's outcome: proposed candidates + NROY mask + summary."""

    theta_candidates: Float[Array, "N D"]
    """Candidate parameter samples (unconstrained flat vector)."""
    m_sim_candidates: Float[Array, "N M"]
    """Simulated moments at each candidate."""
    implausibility: Float[Array, "N"]
    nroy_mask: Bool[Array, "N"]
    threshold: float
    n_in: int
    n_out: int

    @property
    def retention_rate(self) -> float:
        return self.n_out / max(self.n_in, 1)

    def nroy_theta(self) -> Float[Array, "K D"]:
        idx = np.flatnonzero(np.asarray(self.nroy_mask))
        return self.theta_candidates[idx]
