"""HM -> SNPE pipeline helpers shared between the T3.30 gate and the worker.

These were lifted out of ``scripts/run_t330_gate.py`` so the calibration
worker (``run_calibration``) and the gate runner compute posteriors the
same way. Keeping them here, not under ``abm.calibration``, because they
compose several abm packages plus filter by a presence mask the worker
owns; they are not primitives the abm package itself needs to ship.

Scope
-----
* :func:`identify_orphan_parameters` — SVD-based structural identifiability
  screen over the moment Jacobian. Parameters whose coordinate axis has
  trivial projection onto the identified subspace are orphaned (zero-
  gradient *or* collinear cluster siblings). Optional ``presence_mask``
  restricts the Jacobian to moments the current dataset actually carries,
  so orphan labels reflect "unidentified given this data", not "unidentified
  against the full default-spec layout".
* :func:`variance_budget_from_pool` — HM discrepancy budget calibrated from
  the prior-predictive variance (optionally filtered to present moments).
* :func:`prior_bounds` — wide-but-finite SBI prior box derived from the
  prior's empirical quantiles + 20% padding. Tight bounds cause 0%-
  acceptance hangs in rejection sampling; this widens to the prior's
  natural support.
* :func:`build_prior_predictive_pool` — N simulations from the prior in
  unconstrained flat space; returns ``(theta, x)`` matrices. Optional
  presence mask filters ``x`` columns to the observed subset.
* :func:`hm_preshrink_pool` — per-round HM pre-shrinkage. Runs N waves,
  accumulates NROY candidates, backfills below ``min_pool_size`` so SNPE
  has enough data to fit a stable flow.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from abm.calibration.hm.core import VarianceBudget
from abm.calibration.hm.wave import HMWaveConfig, run_hm_waves
from abm.calibration.identifiability.jacobian import moment_jacobian
from abm.calibration.priors import hierarchical_prior_model
from abm.calibration.smm.param_space import ParamSpace
from abm.kernel.kernel import run_kernel
from abm.kernel.types import KernelConfig, KernelInputs
from abm.observation.moments import DEFAULT_SPEC, project_kernel_output

__all__ = [
    "OrphanScreen",
    "build_prior_predictive_pool",
    "hm_preshrink_pool",
    "identify_orphan_parameters",
    "prior_bounds",
    "simulate_moments_full",
    "variance_budget_from_pool",
]


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def simulate_moments_full(
    cfg: KernelConfig,
    inputs: KernelInputs,
    params,
    key: jax.Array,
) -> np.ndarray:
    """Run the kernel and return the flat ``DEFAULT_SPEC`` moment vector."""
    out = run_kernel(cfg, inputs, params, key)
    moments = project_kernel_output(out, cfg, DEFAULT_SPEC)
    return np.asarray(moments.values, dtype=np.float64)


# ---------------------------------------------------------------------------
# Identifiability screen
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OrphanScreen:
    """Result of the SVD-based identifiability screen.

    ``is_orphan[d]`` is True when the d-th parameter's projection onto the
    identified subspace of the moment Jacobian has norm below ``threshold``
    -- i.e. the data cannot distinguish it from a direction already ruled
    by another parameter (collinearity) or from no direction at all
    (zero-gradient).
    """

    is_orphan: tuple[bool, ...]
    sensitivity: dict[str, float]
    orphan_names: tuple[str, ...]
    identified_mask: np.ndarray
    """Boolean (D,) -- True where the parameter is identified."""
    threshold: float
    n_present_moments: int


def identify_orphan_parameters(
    cfg: KernelConfig,
    inputs: KernelInputs,
    space: ParamSpace,
    priors,
    names: tuple[str, ...],
    *,
    presence_mask: np.ndarray | None = None,
    threshold: float = 0.9,
    rank_threshold: float = 1e-6,
    seed: int = 0,
) -> OrphanScreen:
    """Screen parameters by SVD on the moment Jacobian at a reference theta.

    ``presence_mask`` (shape ``(M,)``, bool) — when supplied, J's rows are
    restricted to present moments before SVD. A parameter that only feeds
    into absent moment blocks is flagged orphaned *for this dataset* and
    surfaced as a warning.

    Returns an :class:`OrphanScreen` with booleans, sensitivity scores,
    and the identified mask for downstream validators.
    """
    theta0_params = hierarchical_prior_model(jax.random.PRNGKey(seed), cfg, priors)
    theta0_flat = space.to_unconstrained(theta0_params)

    def sim(params):
        out = run_kernel(cfg, inputs, params, jax.random.PRNGKey(seed))
        return project_kernel_output(out, cfg, DEFAULT_SPEC).values

    J = np.asarray(moment_jacobian(sim, space, theta0_flat))
    if presence_mask is not None:
        mask = np.asarray(presence_mask, dtype=bool)
        if mask.size != J.shape[0]:
            raise ValueError(
                f"presence_mask size {mask.size} != J rows {J.shape[0]}"
            )
        J = J[mask, :]
    _, s, Vt = np.linalg.svd(J, full_matrices=False)
    s_max = s[0] if s.size else 1.0
    if s_max == 0:
        s_max = 1.0
    rank_cutoff = s > (rank_threshold * s_max)
    V_top = Vt[rank_cutoff, :]
    if V_top.shape[0] == 0:
        # Degenerate: J is effectively zero. Everything is an orphan.
        sensitivity = np.zeros(len(names), dtype=np.float64)
    else:
        sensitivity = np.linalg.norm(V_top, axis=0)
    is_orphan = tuple(bool(x < threshold) for x in sensitivity)
    identified_mask = np.array([not o for o in is_orphan])
    orphan_names = tuple(n for n, orph in zip(names, is_orphan, strict=False) if orph)
    sensitivity_map = {
        n: float(v) for n, v in zip(names, sensitivity, strict=False)
    }
    return OrphanScreen(
        is_orphan=is_orphan,
        sensitivity=sensitivity_map,
        orphan_names=orphan_names,
        identified_mask=identified_mask,
        threshold=threshold,
        n_present_moments=int(J.shape[0]),
    )


# ---------------------------------------------------------------------------
# Variance budget + prior bounds
# ---------------------------------------------------------------------------


def variance_budget_from_pool(
    x_pool: np.ndarray,
    *,
    variance_fraction: float = 0.25,
    magnitude_fraction: float = 0.05,
    floor: float = 1e-6,
) -> VarianceBudget:
    """HM discrepancy budget from the prior-predictive pool.

    Per-moment variance is the max of ``variance_fraction * var_pp`` (slack
    proportional to prior-predictive spread) and ``(magnitude_fraction *
    mean|x|)**2`` (relative-magnitude floor so moments with tiny natural
    variance get a non-zero tolerance). Floored at ``floor`` to avoid
    divide-by-near-zero in the implausibility denominator.
    """
    var_pp = x_pool.var(axis=0, ddof=1)
    magnitude = np.abs(x_pool).mean(axis=0)
    mag_slack = (magnitude_fraction * magnitude) ** 2
    var_disc = np.maximum(variance_fraction * var_pp, mag_slack).astype(np.float32)
    var_disc = np.clip(var_disc, floor, None)
    zeros = np.zeros_like(var_disc)
    return VarianceBudget(
        var_obs=jnp.asarray(zeros),
        var_sim=jnp.asarray(zeros),
        var_disc=jnp.asarray(var_disc),
    )


def prior_bounds(
    cfg: KernelConfig,
    priors,
    space: ParamSpace,
    *,
    n_probe: int = 4000,
    seed: int = 42,
    pad_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Wide-but-finite bounds that cover the prior's natural support.

    Draws ``n_probe`` prior samples, takes ``[p0.1%, p99.9%]`` per dim and
    pads by ``pad_fraction`` of the central span. Generous on purpose —
    SBI's BoxUniform drives rejection sampling in ``posterior.sample()``;
    tight bounds cause 0%-acceptance hangs when the learned flow places
    any mass outside the box.
    """
    key = jax.random.PRNGKey(seed)
    rows: list[np.ndarray] = []
    for _ in range(n_probe):
        k, key = jax.random.split(key)
        params = hierarchical_prior_model(k, cfg, priors)
        rows.append(np.asarray(space.to_unconstrained(params), dtype=np.float64))
    flat = np.stack(rows, axis=0)
    lo = np.percentile(flat, 0.1, axis=0)
    hi = np.percentile(flat, 99.9, axis=0)
    span = np.maximum(hi - lo, 1e-2)
    pad = pad_fraction * span
    return lo - pad, hi + pad


# ---------------------------------------------------------------------------
# Prior predictive pool
# ---------------------------------------------------------------------------


def build_prior_predictive_pool(
    cfg: KernelConfig,
    inputs: KernelInputs,
    space: ParamSpace,
    priors,
    n: int,
    seed: int,
    *,
    presence_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate ``n`` prior-predictive pairs.

    Returns ``(theta_flat [n, D], x [n, M])``. When ``presence_mask`` is
    supplied, ``x`` is filtered to present moment columns (``M`` becomes
    the number of True entries).
    """
    key = jax.random.PRNGKey(seed)
    theta_list: list[np.ndarray] = []
    x_list: list[np.ndarray] = []
    mask = np.asarray(presence_mask, dtype=bool) if presence_mask is not None else None
    for _ in range(n):
        k_sample, k_sim, key = jax.random.split(key, 3)
        params = hierarchical_prior_model(k_sample, cfg, priors)
        theta_flat = np.asarray(space.to_unconstrained(params), dtype=np.float64)
        moments = simulate_moments_full(cfg, inputs, params, k_sim)
        if mask is not None:
            moments = moments[mask]
        theta_list.append(theta_flat)
        x_list.append(moments)
    return np.stack(theta_list, axis=0), np.stack(x_list, axis=0)


# ---------------------------------------------------------------------------
# HM pre-shrinkage
# ---------------------------------------------------------------------------


def hm_preshrink_pool(
    cfg: KernelConfig,
    inputs: KernelInputs,
    space: ParamSpace,
    priors,
    x_obs: np.ndarray,
    budget: VarianceBudget,
    *,
    n_waves: int,
    n_per_wave: int,
    threshold: float = 3.0,
    seed: int = 0,
    min_pool_size: int = 100,
    presence_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-x_obs HM pre-shrinkage; returns the SNPE training pool.

    ``x_obs`` must be on the same (filtered) layout as the ``x`` columns
    produced by :func:`build_prior_predictive_pool` (i.e. length matches
    the presence mask). Returns ``(theta_pool, x_pool, nroy_final)``.
    """
    key = jax.random.PRNGKey(seed)
    mask = np.asarray(presence_mask, dtype=bool) if presence_mask is not None else None

    def sim_single(theta_flat):
        params = space.from_unconstrained(theta_flat)
        out = run_kernel(cfg, inputs, params, jax.random.PRNGKey(seed))
        m = project_kernel_output(out, cfg, DEFAULT_SPEC).values
        if mask is not None:
            m = m[jnp.asarray(mask)]
        return m

    def prior_sampler_jax(k, n):
        keys = jax.random.split(k, n)

        def _one(kk):
            params = hierarchical_prior_model(kk, cfg, priors)
            return space.to_unconstrained(params)

        return jax.vmap(_one)(keys)

    hm_cfg = HMWaveConfig(
        n_candidates_per_wave=n_per_wave,
        max_waves=n_waves,
        threshold=threshold,
        min_retention_improvement=0.02,
    )
    waves = run_hm_waves(
        sim_single, jnp.asarray(x_obs, dtype=jnp.float32), budget,
        prior_sampler_jax, key=key, config=hm_cfg,
    )

    theta_parts: list[np.ndarray] = []
    x_parts: list[np.ndarray] = []
    for w in waves:
        wmask = np.asarray(w.nroy_mask)
        if wmask.any():
            theta_parts.append(np.asarray(w.theta_candidates)[wmask])
            x_parts.append(np.asarray(w.m_sim_candidates)[wmask])
    if not theta_parts:
        last = waves[-1]
        theta_parts.append(np.asarray(last.theta_candidates))
        x_parts.append(np.asarray(last.m_sim_candidates))
    theta_pool = np.concatenate(theta_parts, axis=0).astype(np.float64)
    x_pool = np.concatenate(x_parts, axis=0).astype(np.float64)
    nroy_final = waves[-1].n_out

    if theta_pool.shape[0] < min_pool_size:
        need = min_pool_size - theta_pool.shape[0]
        bf_key = jax.random.PRNGKey(seed + 31337)
        extra_theta: list[np.ndarray] = []
        extra_x: list[np.ndarray] = []
        for _ in range(need):
            k, bf_key = jax.random.split(bf_key)
            params = hierarchical_prior_model(k, cfg, priors)
            theta_flat = np.asarray(space.to_unconstrained(params), dtype=np.float64)
            extra_theta.append(theta_flat)
            extra_x.append(np.asarray(sim_single(jnp.asarray(theta_flat)), dtype=np.float64))
        theta_pool = np.concatenate([theta_pool, np.stack(extra_theta, 0)], axis=0)
        x_pool = np.concatenate([x_pool, np.stack(extra_x, 0)], axis=0)

    return theta_pool, x_pool, int(nroy_final)
