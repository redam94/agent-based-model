"""HM wave runner (T3.25): iterate implausibility until NROY stabilises.

Each wave draws ``n_candidates`` parameter samples, simulates, computes
implausibility, retains the NROY, and feeds it to the next wave's proposal.
Typical recipe: 3-5 waves on synthetic data; loop exits when retention
rate stops decreasing *or* the NROY volume plateaus.

Proposal strategy
-----------------
* **Wave 1**: draw from the prior.
* **Wave k+1**: draw from a Gaussian centred on the current NROY's
  coordinate-wise mean with covariance scaled to the NROY's empirical
  spread. This is the simplest honest proposal; a full ellipsoid or
  emulator-guided proposal is a follow-up.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from abm.calibration.hm.core import VarianceBudget, WaveResult, implausibility, retain_nroy

__all__ = ["HMWaveConfig", "run_hm_waves"]

SimFn = Callable[[Float[Array, "D"]], Float[Array, "M"]]


@dataclass(frozen=True)
class HMWaveConfig:
    n_candidates_per_wave: int = 500
    max_waves: int = 5
    threshold: float = 3.0
    min_retention_improvement: float = 0.05
    """Stop if successive waves' retention rates differ by less than this."""
    proposal_inflation: float = 1.5
    """Scale for Gaussian proposal covariance relative to NROY sample covariance."""


def run_hm_waves(
    sim_single: SimFn,
    m_obs: Float[Array, "M"],
    budget: VarianceBudget,
    prior_sampler: Callable[[PRNGKeyArray, int], Float[Array, "N D"]],
    *,
    key: PRNGKeyArray,
    config: HMWaveConfig | None = None,
) -> tuple[WaveResult, ...]:
    """Run the wave loop and return every wave's :class:`WaveResult`.

    ``sim_single(theta) -> moments`` is the per-candidate simulator (the
    caller is expected to have already set up CRN averaging if needed).
    ``prior_sampler(key, n) -> (n, D)`` draws from the calibration prior
    in unconstrained flat space.

    The loop is intentionally serial — wave k's proposal depends on
    wave k-1's NROY. Within a wave, candidate simulations are ``vmap``'d.
    """
    if config is None:
        config = HMWaveConfig()

    results: list[WaveResult] = []
    nroy_theta: Float[Array, "K D"] | None = None
    prev_retention: float | None = None

    sim_batch = jax.vmap(sim_single)

    for _wave_idx in range(config.max_waves):
        key, k_prop, k_sim_unused = jax.random.split(key, 3)
        del k_sim_unused  # sim_single closes over its own PRNG via CRN

        if nroy_theta is None or nroy_theta.shape[0] < 5:
            theta_cands = prior_sampler(k_prop, config.n_candidates_per_wave)
        else:
            mu = nroy_theta.mean(axis=0)
            cov = jnp.cov(nroy_theta.T) * (config.proposal_inflation ** 2)
            cov = cov + 1e-6 * jnp.eye(cov.shape[0])  # jitter for Cholesky
            L = jnp.linalg.cholesky(cov)
            z = jax.random.normal(
                k_prop, shape=(config.n_candidates_per_wave, mu.shape[0])
            )
            theta_cands = mu[None, :] + z @ L.T

        m_sim = sim_batch(theta_cands)
        imp = implausibility(m_sim, m_obs, budget)
        mask = retain_nroy(imp, threshold=config.threshold)
        n_out = int(mask.sum())
        result = WaveResult(
            theta_candidates=theta_cands,
            m_sim_candidates=m_sim,
            implausibility=imp,
            nroy_mask=mask,
            threshold=config.threshold,
            n_in=int(theta_cands.shape[0]),
            n_out=n_out,
        )
        results.append(result)
        nroy_theta = result.nroy_theta()

        if (
            prev_retention is not None
            and abs(prev_retention - result.retention_rate)
            < config.min_retention_improvement
        ):
            break
        prev_retention = result.retention_rate

    return tuple(results)
