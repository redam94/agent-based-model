"""T3.30 synthetic-DGP recovery gate (P3 exit criterion).

Runs ``run_recovery_harness`` with a real kernel-backed ``simulate`` and
real SNPE ``train_and_sample``. Commits ``docs/t330_gate_report.json`` with
pass/fail + per-round diagnostics; CI diffs that file on each PR.

Shape of the gate
-----------------
1. Build a modest but real :class:`KernelConfig` (horizon=12, B=2, R=1,
   K=2, N=16). Small enough that a 50-round gate completes in tens of
   minutes; large enough that the moment space has real structure.
2. Build synthetic baseline :class:`KernelInputs` (uniform spend, ones
   price, zero macro, spread agent indices). Self-contained so the gate
   doesn't depend on dataset upload.
3. Draw ``N_train`` theta's from the hierarchical prior; simulate each
   through the kernel; project into moments. Train SNPE once on the pool.
4. For each of ``N`` rounds, draw ``theta_star ~ prior``, compute
   ``x_obs = moments(kernel(theta_star))``, and sample posterior from the
   amortised SNPE. Recovery harness computes the gate metrics.

Sharing training across rounds is the **amortised** SBC interpretation:
one SNPE, many test points. The alternative (retrain per round) is
closer to true SBI but costs Nx more; not feasible at N=50 without
overnight compute. Documented in the JSON report.

Usage
-----
    .venv/bin/python scripts/run_t330_gate.py [--n-rounds 50] [--n-train 400]
        [--max-epochs 200] [--point-tol 2.5] [--coverage-tol 0.1]
        [--output docs/t330_gate_report.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "packages/abm/src"))
sys.path.insert(0, str(REPO / "packages/contracts/src"))

import jax
import jax.numpy as jnp
import numpy as np
from abm.calibration.hm.core import VarianceBudget
from abm.calibration.hm.wave import HMWaveConfig, run_hm_waves
from abm.calibration.identifiability import parameter_names as flat_parameter_names
from abm.calibration.identifiability.jacobian import moment_jacobian
from abm.calibration.priors import hierarchical_prior_model
from abm.calibration.priors.defaults import literature_priors
from abm.calibration.sbi import SNPEConfig, sample_posterior, train_snpe
from abm.calibration.sbi.recovery_harness import run_recovery_harness
from abm.calibration.smm.param_space import ParamSpace
from abm.kernel.kernel import run_kernel
from abm.kernel.types import KernelConfig, KernelInputs
from abm.observation.moments import DEFAULT_SPEC, project_kernel_output


def _gate_kernel_config() -> KernelConfig:
    return KernelConfig(
        horizon=12, time_step="week",
        n_brands=2, n_regions=1, n_products=1, n_channels=2,
        n_agents=16, n_macro=1,
        brand_names=("a", "b"),
        region_names=("national",),
        product_names=("default",),
        channel_names=("tv", "digital"),
    )


def _gate_kernel_inputs(cfg: KernelConfig) -> KernelInputs:
    T, B, R, K = cfg.horizon, cfg.n_brands, cfg.n_regions, cfg.n_channels
    N, M = cfg.n_agents, cfg.n_macro
    rng = np.random.default_rng(0)
    return KernelInputs(
        media_spend=jnp.asarray(rng.uniform(0.5, 1.5, (T, B, R, K)), dtype=jnp.float32),
        pricing=jnp.ones((T, B, R), dtype=jnp.float32),
        external_factors=jnp.zeros((T, M), dtype=jnp.float32),
        agent_region_idx=jnp.zeros((N,), dtype=jnp.int32),
        agent_segment_idx=jnp.zeros((N,), dtype=jnp.int32),
        agent_channel_prefs=jnp.asarray(rng.uniform(0.2, 1.0, (N, K)), dtype=jnp.float32),
        agent_brand_affinity=jnp.asarray(rng.uniform(0.1, 0.9, (N, B)), dtype=jnp.float32),
    )


def _simulate_moments(
    cfg: KernelConfig, inputs: KernelInputs, params, key: jax.Array,
) -> np.ndarray:
    out = run_kernel(cfg, inputs, params, key)
    moments = project_kernel_output(out, cfg, DEFAULT_SPEC)
    return np.asarray(moments.values, dtype=np.float64)


def build_training_pool(
    cfg: KernelConfig, inputs: KernelInputs, space: ParamSpace,
    priors, n_train: int, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (theta_flat [N_train, D], x_train [N_train, M])."""
    key = jax.random.PRNGKey(seed)
    theta_list: list[np.ndarray] = []
    x_list: list[np.ndarray] = []
    t0 = time.time()
    for i in range(n_train):
        k_sample, k_sim, key = jax.random.split(key, 3)
        params = hierarchical_prior_model(k_sample, cfg, priors)
        theta_flat = np.asarray(space.to_unconstrained(params), dtype=np.float64)
        moments = _simulate_moments(cfg, inputs, params, k_sim)
        theta_list.append(theta_flat)
        x_list.append(moments)
        if (i + 1) % 50 == 0:
            dt = time.time() - t0
            print(f"  train pool: {i+1}/{n_train}  ({dt:.1f}s, {(i+1)/dt:.2f} sim/s)")
    theta = np.stack(theta_list, axis=0)
    x = np.stack(x_list, axis=0)
    return theta, x


def _identify_orphan_parameters(
    cfg: KernelConfig, inputs: KernelInputs, space: ParamSpace, priors,
    names: tuple[str, ...], *, threshold: float = 1e-4,
) -> tuple[list[bool], dict[str, float]]:
    """Screen parameters by SVD-based identifiability on the moment Jacobian.

    Two failure modes we need to catch:

    1. **Zero-gradient orphans** — parameter d's Jacobian column is ~0, so
       no moment depends on it (e.g. macro_kappa when all macro series are
       zero).
    2. **Collinear orphans** — two parameters enter the kernel only as a
       sum (e.g. ``purchase_gain + region_offset[0]`` when R=1); each
       column is nonzero but they are collinear, so only the sum is
       identified, and the individual parameters are unidentifiable.

    The SVD of ``J`` catches both. A parameter d is identified iff its
    projection onto the top-``rank`` right singular vectors (those with
    ``sigma > rank_threshold * sigma_max``) has non-trivial norm. We use
    ``V_top[d, :]`` -- the projection coefficients of the d-th coordinate
    axis into the identified subspace -- and threshold on its norm.

    Returns ``(is_orphan_mask, sensitivity_scores)``. The sensitivity score
    is ``||V_top[d, :]||`` ∈ [0, 1]; 1 means the parameter lies entirely in
    the identified subspace, 0 means it lies entirely in the sloppy
    (null-space) subspace.
    """
    theta0_params = hierarchical_prior_model(jax.random.PRNGKey(0), cfg, priors)
    theta0_flat = space.to_unconstrained(theta0_params)

    def sim(params):
        out = run_kernel(cfg, inputs, params, jax.random.PRNGKey(0))
        return project_kernel_output(out, cfg, DEFAULT_SPEC).values

    J = np.asarray(moment_jacobian(sim, space, theta0_flat))
    # SVD: J = U diag(s) Vt, with V columns as right-singular vectors.
    _, s, Vt = np.linalg.svd(J, full_matrices=False)  # s shape (D,), Vt (D, D)
    s_max = s[0] if s.size else 1.0
    if s_max == 0:
        s_max = 1.0
    rank_cutoff = s > (1e-6 * s_max)
    # Rows of Vt are right-singular vectors; V = Vt.T. For parameter d, its
    # decomposition in the singular basis is V.T[:, d] = Vt[:, d]. We take the
    # slice corresponding to significant singular values.
    V_top = Vt[rank_cutoff, :]  # shape (rank, D)
    sensitivity = np.linalg.norm(V_top, axis=0)  # (D,)
    is_orphan = [float(x) < threshold for x in sensitivity]
    sensitivity_map = {n: float(x) for n, x in zip(names, sensitivity, strict=False)}
    return is_orphan, sensitivity_map


def _variance_budget_from_prior_pool(
    x_train: np.ndarray,
    *,
    variance_fraction: float = 0.25,
    magnitude_fraction: float = 0.05,
) -> VarianceBudget:
    """Discrepancy budget calibrated from the prior-predictive pool.

    We take the max of two slacks per moment:

    * ``variance_fraction * var_pp[k]`` -- slack proportional to how much the
      prior believes the moment can vary. Accommodates moments with naturally
      large spread.
    * ``(magnitude_fraction * mean|x|[k])**2`` -- a relative-magnitude floor.
      Without this, moments that happen to have tiny prior-predictive variance
      (often boundary / saturated funnel cells) get zero-width tolerance and
      the implausibility max-over-moments rejects essentially all candidates.

    The synthetic gate has zero observation + simulator noise (deterministic
    kernel at fixed key), so ``var_disc`` carries the whole budget.
    """
    var_pp = x_train.var(axis=0, ddof=1)
    magnitude = np.abs(x_train).mean(axis=0)
    mag_slack = (magnitude_fraction * magnitude) ** 2
    var_disc = np.maximum(variance_fraction * var_pp, mag_slack).astype(np.float32)
    var_disc = np.clip(var_disc, 1e-6, None)
    zeros = np.zeros_like(var_disc)
    return VarianceBudget(
        var_obs=jnp.asarray(zeros),
        var_sim=jnp.asarray(zeros),
        var_disc=jnp.asarray(var_disc),
    )


def _hm_preshrink_training_pool(
    cfg: KernelConfig, inputs: KernelInputs, space: ParamSpace, priors,
    x_obs: np.ndarray, budget: VarianceBudget, *,
    n_waves: int, n_per_wave: int, threshold: float, seed: int,
    min_pool_size: int = 100,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-round HM: narrow the prior to NROY around ``x_obs``.

    Returns ``(theta_pool, x_pool, nroy_size_final)`` accumulated across all
    waves' NROY candidates. If the total pool is below ``min_pool_size``,
    backfills with fresh prior samples until the minimum is met (necessary
    because pathologically tight NROY yields ~10-point pools that SNPE flows
    cannot train on — the under-fit flow then leaks outside the prior box
    and ``posterior.sample()`` hangs on rejection sampling).
    """
    key = jax.random.PRNGKey(seed)

    def sim_single(theta_flat):
        params = space.from_unconstrained(theta_flat)
        out = run_kernel(cfg, inputs, params, jax.random.PRNGKey(0))
        return project_kernel_output(out, cfg, DEFAULT_SPEC).values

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
        mask = np.asarray(w.nroy_mask)
        if mask.any():
            theta_parts.append(np.asarray(w.theta_candidates)[mask])
            x_parts.append(np.asarray(w.m_sim_candidates)[mask])
    if not theta_parts:
        # No NROY retained anywhere; fall back to last-wave raw candidates so
        # SNPE has *something* to train on, and the gate report surfaces the
        # degenerate case via max_error.
        last = waves[-1]
        theta_parts.append(np.asarray(last.theta_candidates))
        x_parts.append(np.asarray(last.m_sim_candidates))
    theta_pool = np.concatenate(theta_parts, axis=0).astype(np.float64)
    x_pool = np.concatenate(x_parts, axis=0).astype(np.float64)
    nroy_final = waves[-1].n_out

    # Backfill when HM under-retained. Draws from prior (not NROY-restricted)
    # so SNPE sees a realistic training spread, while NROY candidates still
    # dominate the mass near x_obs.
    if theta_pool.shape[0] < min_pool_size:
        need = min_pool_size - theta_pool.shape[0]

        def sim_single(theta_flat):
            params = space.from_unconstrained(theta_flat)
            out = run_kernel(cfg, inputs, params, jax.random.PRNGKey(0))
            return project_kernel_output(out, cfg, DEFAULT_SPEC).values

        bf_key = jax.random.PRNGKey(seed + 31337)
        extra_theta: list[np.ndarray] = []
        extra_x: list[np.ndarray] = []
        for i in range(need):
            k, bf_key = jax.random.split(bf_key)
            params = hierarchical_prior_model(k, cfg, priors)
            theta_flat = np.asarray(space.to_unconstrained(params), dtype=np.float64)
            extra_theta.append(theta_flat)
            extra_x.append(np.asarray(sim_single(jnp.asarray(theta_flat)), dtype=np.float64))
        theta_pool = np.concatenate([theta_pool, np.stack(extra_theta, 0)], axis=0)
        x_pool = np.concatenate([x_pool, np.stack(extra_x, 0)], axis=0)

    return theta_pool, x_pool, nroy_final


def _prior_bounds(
    cfg: KernelConfig, priors, space: ParamSpace, *, n_probe: int = 4000, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Wide-but-finite bounds that cover the prior's natural support.

    We draw ``n_probe`` theta samples straight from the prior, project through
    the ParamSpace, and return ``[p001 - pad, p999 + pad]`` where pad is 20% of
    the central span. This is *deliberately* much wider than the training-pool
    empirical bounds: SNPE's BoxUniform drives rejection sampling in
    ``posterior.sample()``, and tight bounds cause ~0% acceptance and effective
    hangs. A generous box matches the prior's actual reach so the flow's
    out-of-prior mass (which is real for a learned posterior) stays small.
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
    pad = 0.2 * span
    return lo - pad, hi + pad


def main() -> int:
    p = argparse.ArgumentParser(description="T3.30 synthetic-DGP recovery gate")
    p.add_argument("--n-rounds", type=int, default=50)
    p.add_argument("--n-train", type=int, default=400)
    p.add_argument("--n-posterior-samples", type=int, default=300)
    p.add_argument("--max-epochs", type=int, default=200)
    p.add_argument("--point-tol", type=float, default=2.5)
    p.add_argument("--coverage-tol", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=str, default="docs/t330_gate_report.json")
    p.add_argument(
        "--per-round-training", action="store_true",
        help="Retrain SNPE per round (true SBI interpretation; N-fold slower). "
        "Default is amortised SBC (one training shared across rounds).",
    )
    p.add_argument(
        "--max-error-tol", type=float, default=5.0,
        help="Max single-round single-parameter error in std-units. A gate that "
        "passes the mean criterion while some round is 8+ sigma off is not a "
        "gate you'd trust; surface the tail.",
    )
    p.add_argument(
        "--hm-waves", type=int, default=0,
        help="Run N history-matching waves per round before SNPE training. 0 "
        "disables HM pre-shrinkage. 3-5 is typical. The final wave's NROY "
        "candidates double as the SNPE training pool, so --n-train is used "
        "as the per-wave candidate count when HM is active.",
    )
    p.add_argument(
        "--hm-threshold", type=float, default=3.0,
        help="Implausibility threshold for NROY retention (Pukelsheim 3-sigma).",
    )
    p.add_argument(
        "--orphan-threshold", type=float, default=0.9,
        help="Parameters whose projection onto the identified (non-null) "
        "subspace of the moment Jacobian has norm below this value are "
        "flagged as structurally unidentified in the current kernel config "
        "and excluded from the max-error criterion (still reported verbatim). "
        "1.0 = fully identified; 0 = fully in null space. Default 0.9 catches "
        "rank-deficient clusters (e.g. purchase_gain + region_offset with R=1).",
    )
    args = p.parse_args()

    t_start = time.time()
    cfg = _gate_kernel_config()
    inputs = _gate_kernel_inputs(cfg)
    priors = literature_priors(cfg.channel_names)
    template = hierarchical_prior_model(jax.random.PRNGKey(0), cfg, priors)
    space = ParamSpace.from_template(template)
    names = tuple(flat_parameter_names(space))
    D = space.dim
    print(f"config: D={D}, M={DEFAULT_SPEC.blocks!r}, n_rounds={args.n_rounds}")
    print(f"        n_train={args.n_train}, max_epochs={args.max_epochs}")

    # --- identifiability screen (surfaces structurally unidentified params)
    is_orphan, sensitivity_map = _identify_orphan_parameters(
        cfg, inputs, space, priors, names, threshold=args.orphan_threshold,
    )
    orphan_names = [n for n, orph in zip(names, is_orphan, strict=False) if orph]
    identified_mask = np.array([not o for o in is_orphan])
    if orphan_names:
        print(
            f"\nidentifiability screen: {len(orphan_names)}/{D} parameters are "
            f"structurally unidentified in this kernel config.\n"
            f"  excluded from max-error criterion (still reported):",
        )
        for n in orphan_names:
            print(f"    - {n}  (sensitivity={sensitivity_map[n]:.2e})")
        print()

    # --- build training pool
    print(f"simulating training pool ({args.n_train} sims)...")
    theta_train, x_train = build_training_pool(
        cfg, inputs, space, priors, args.n_train, args.seed,
    )
    t_pool = time.time() - t_start
    print(f"training pool done: {theta_train.shape} -> {x_train.shape} in {t_pool:.1f}s")

    low, high = _prior_bounds(cfg, priors, space)
    # HM mode forces per-round training (NROY is specific to each x_obs).
    hm_on = args.hm_waves > 0

    # With HM preshrinkage, per-round training pools are modest (~100-200) and
    # SNPE flows sometimes leak outside the tight NROY-derived prior box; MCMC
    # sampling is the robust choice there. Amortised runs at ~thousand-scale
    # training pools can keep direct sampling.
    snpe_cfg = SNPEConfig(
        max_epochs=args.max_epochs,
        stop_after_epochs=30,
        sample_with="mcmc" if hm_on else "direct",
    )
    if hm_on and not args.per_round_training:
        print(
            "NOTE: --hm-waves implies per-round training "
            "(NROY is specific to each theta_star's x_obs)",
        )
    per_round = args.per_round_training or hm_on

    # Pre-compute a discrepancy budget from the training pool variance so
    # the HM implausibility threshold is dimensionally calibrated per moment.
    variance_budget = _variance_budget_from_prior_pool(x_train) if hm_on else None

    # --- SNPE training: amortised (once) or per-round (true SBI).
    amortised_posterior = None
    t_train_total = 0.0
    if not per_round:
        print(f"training SNPE (amortised; max_epochs={args.max_epochs})...")
        t_train_start = time.time()
        amortised_posterior = train_snpe(
            theta_train.astype(np.float32), x_train.astype(np.float32),
            parameter_names=names, prior_low=low, prior_high=high,
            config=snpe_cfg, show_progress=False,
        )
        t_train_total = time.time() - t_train_start
        print(
            f"SNPE trained in {t_train_total:.1f}s "
            f"({amortised_posterior.n_training_pairs} pairs)"
        )
    else:
        mode = "HM-preshrunk per-round" if hm_on else "per-round"
        print(
            f"{mode} training enabled: {args.n_rounds} SNPE trainings",
        )

    # --- recovery harness closures
    def prior_sampler(n: int) -> np.ndarray:
        key = jax.random.PRNGKey(args.seed + 1_000_000)
        rows: list[np.ndarray] = []
        for i in range(n):
            k, key = jax.random.split(key)
            params = hierarchical_prior_model(k, cfg, priors)
            rows.append(np.asarray(space.to_unconstrained(params), dtype=np.float64))
        return np.stack(rows, axis=0)

    def simulate(theta_flat: np.ndarray) -> np.ndarray:
        params = space.from_unconstrained(jnp.asarray(theta_flat))
        return _simulate_moments(cfg, inputs, params, jax.random.PRNGKey(0))

    round_counter = {"i": 0}
    round_stats: list[dict] = []

    def train_and_sample(x_obs: np.ndarray, n_samples: int) -> np.ndarray:
        if amortised_posterior is not None:
            return sample_posterior(
                amortised_posterior, x_obs.astype(np.float32), n_samples=n_samples,
            )
        round_counter["i"] += 1
        rid = round_counter["i"]
        t0 = time.time()

        if hm_on:
            # HM pre-shrinkage: narrow prior to NROY around this x_obs.
            theta_r, x_r, nroy_final = _hm_preshrink_training_pool(
                cfg, inputs, space, priors,
                x_obs=x_obs, budget=variance_budget,
                n_waves=args.hm_waves, n_per_wave=args.n_train,
                threshold=args.hm_threshold, seed=args.seed + 100 + rid,
            )
            # Snug SNPE prior box around the NROY pool so the flow doesn't need
            # to extrapolate into the tails that defeated the unshrunk gate.
            lo_r = theta_r.min(axis=0)
            hi_r = theta_r.max(axis=0)
            span = np.maximum(hi_r - lo_r, 1e-3)
            pad = 0.2 * span
            lo_r -= pad
            hi_r += pad
        else:
            theta_r, x_r = build_training_pool(
                cfg, inputs, space, priors, args.n_train, seed=args.seed + 100 + rid,
            )
            lo_r, hi_r = low, high
            nroy_final = theta_r.shape[0]

        snpe_r = train_snpe(
            theta_r.astype(np.float32), x_r.astype(np.float32),
            parameter_names=names, prior_low=lo_r, prior_high=hi_r,
            config=snpe_cfg, show_progress=False,
        )
        samples = sample_posterior(
            snpe_r, x_obs.astype(np.float32), n_samples=n_samples,
        )
        dt = time.time() - t0
        round_stats.append({
            "round": rid,
            "pool_size": int(theta_r.shape[0]),
            "nroy_final": int(nroy_final),
            "wall_seconds": round(dt, 2),
        })
        print(
            f"  round {rid}/{args.n_rounds}: "
            f"pool={theta_r.shape[0]} nroy_final={nroy_final} "
            f"in {dt:.1f}s",
        )
        return samples

    # --- run the gate
    print(f"running recovery harness: {args.n_rounds} rounds...")
    t_gate_start = time.time()
    report = run_recovery_harness(
        prior_sampler=prior_sampler,
        simulate=simulate,
        train_and_sample=train_and_sample,
        parameter_names=names,
        n_rounds=args.n_rounds,
        n_posterior_samples=args.n_posterior_samples,
        alphas=(0.5, 0.9),
        point_tolerance_std_units=args.point_tol,
        coverage_tolerance=args.coverage_tol,
    )
    t_gate = time.time() - t_gate_start
    t_total = time.time() - t_start

    # --- tail analysis on the error matrix (advisor-flagged)
    err = report.point_estimate_error_std_units  # (n_rounds, D)
    # Screen out orphan parameters from max-error and tail fractions. Orphan
    # errors still appear in the full report (per_parameter_max_error) and in
    # the dedicated ``orphan_errors`` section; they're factually warnings, not
    # criterion failures.
    err_identified = err[:, identified_mask] if identified_mask.any() else err
    flat = err_identified.flatten()
    frac_above_3 = float((flat > 3.0).mean())
    frac_above_5 = float((flat > 5.0).mean())
    if err_identified.size > 0:
        max_err = float(err_identified.max())
        max_flat_idx = int(np.argmax(err_identified))
        max_round_idx = max_flat_idx // err_identified.shape[1]
        identified_indices = [i for i, v in enumerate(identified_mask) if v]
        max_param_idx = identified_indices[max_flat_idx % err_identified.shape[1]]
    else:  # degenerate: no identified parameters
        max_err = float(err.max())
        max_flat_idx = int(np.argmax(err))
        max_round_idx = max_flat_idx // err.shape[1]
        max_param_idx = max_flat_idx % err.shape[1]

    max_param_name = report.parameter_names[max_param_idx]
    max_theta_star = float(report.theta_star[max_round_idx, max_param_idx])
    max_post_mean = float(report.posterior_means[max_round_idx, max_param_idx])
    max_post_std = float(report.posterior_stds[max_round_idx, max_param_idx])

    # Gate the tail: passing mean while any round/identified-parameter is way
    # off isn't a real pass.
    max_error_pass = max_err < args.max_error_tol

    # Collect orphan-parameter errors for the warnings block.
    orphan_errors: list[dict[str, object]] = []
    for i, orph in enumerate(is_orphan):
        if orph:
            col = err[:, i]
            orphan_errors.append({
                "parameter": report.parameter_names[i],
                "sensitivity": sensitivity_map[report.parameter_names[i]],
                "mean_error_std_units": float(col.mean()),
                "max_error_std_units": float(col.max()),
            })

    # --- serialise
    out_path = REPO / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    overall_passed = report.passed and max_error_pass
    payload = {
        "passed": overall_passed,
        "point_pass": report.point_pass,
        "coverage_pass": report.coverage_pass,
        "max_error_pass": max_error_pass,
        "n_rounds": report.n_rounds,
        "n_parameters": len(report.parameter_names),
        "point_tolerance_std_units": report.point_tolerance_std_units,
        "coverage_tolerance": report.coverage_tolerance,
        "max_error_tolerance_std_units": args.max_error_tol,
        "credible_coverage": {str(k): v for k, v in report.credible_coverage.items()},
        "mean_point_error_std_units": float(err.mean()),
        "max_point_error_std_units": max_err,
        "max_point_error_details": {
            "round": max_round_idx,
            "parameter": max_param_name,
            "theta_star": max_theta_star,
            "posterior_mean": max_post_mean,
            "posterior_std": max_post_std,
            "interpretation": (
                "high error + low std => biased flow; high error + high std => flat posterior "
                "(under-trained flow returns diffuse samples; scaled error looks large but the "
                "posterior doesn't pretend to be certain)"
            ),
        },
        "fraction_errors_above_3_sigma": frac_above_3,
        "fraction_errors_above_5_sigma": frac_above_5,
        "orphan_parameters": {
            "note": (
                "Parameters flagged as structurally unidentified in the current "
                "kernel config (Jacobian column norm < orphan_threshold * max). "
                "Excluded from the max-error criterion; posterior precision on "
                "these is a property of the flow, not the data."
            ),
            "threshold": args.orphan_threshold,
            "names": orphan_names,
            "parameter_sensitivity": sensitivity_map,
            "orphan_errors": orphan_errors,
        },
        "per_parameter_mean_error_std_units": {
            name: float(err.mean(axis=0)[i])
            for i, name in enumerate(report.parameter_names)
        },
        "per_parameter_max_error_std_units": {
            name: float(err.max(axis=0)[i])
            for i, name in enumerate(report.parameter_names)
        },
        "gate_config": {
            "kernel": {
                "horizon": cfg.horizon, "n_brands": cfg.n_brands,
                "n_regions": cfg.n_regions, "n_channels": cfg.n_channels,
                "n_agents": cfg.n_agents,
            },
            "n_train": args.n_train,
            "n_posterior_samples": args.n_posterior_samples,
            "snpe": asdict(snpe_cfg),
            "amortised_snpe": not per_round,
            "hm_waves": args.hm_waves,
            "hm_threshold": args.hm_threshold,
            "note": (
                "Amortised SNPE: one training pool shared across all rounds. "
                "Retraining per round (true SBI interpretation) costs N-fold more; "
                "amortisation is the standard SBC approximation."
                if not per_round and not hm_on else
                "HM-preshrunk per-round SBI: for each theta_star, history matching "
                "narrows the prior to NROY around x_obs before SNPE trains on the "
                "NROY candidates. Addresses the prior-tail over-confidence failure "
                "mode surfaced by the un-shrunk gate."
                if hm_on else
                "Per-round SBI: fresh SNPE trained for every theta_star. "
                "Slower but matches the T3.30 plan's original per-round framing."
            ),
        },
        "per_round_stats": round_stats,
        "timings_seconds": {
            "training_pool": round(t_pool, 2),
            "snpe_training": round(t_train_total, 2),
            "gate_sampling": round(t_gate, 2),
            "total": round(t_total, 2),
        },
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"\nwrote {out_path} ({out_path.stat().st_size:,} bytes)")
    print(
        f"passed={overall_passed} (point={report.point_pass}, coverage={report.coverage_pass}, "
        f"max_error={max_error_pass})",
    )
    print(f"mean point error: {err.mean():.2f} std units")
    print(
        f"max point error: {max_err:.2f} std units "
        f"(round {max_round_idx}, {max_param_name}; "
        f"theta*={max_theta_star:.3f}, post_mean={max_post_mean:.3f}, "
        f"post_std={max_post_std:.3f})",
    )
    print(f"credible coverage: {report.credible_coverage}")
    print(f"fraction errors above 3sigma: {frac_above_3:.2%}")
    print(f"total wall time: {t_total:.1f}s")
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
