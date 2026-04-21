"""``run_calibration`` — HM + SNPE pipeline against observed target frames.

Pipeline (target-frame calibration, "Option B")
-----------------------------------------------
1. Load dataset + config from the object store.
2. Build ``KernelConfig`` / ``KernelInputs`` via the adapter.
3. Load observed target frames (``brand_sales_target``, ``brand_share_target``,
   ``funnel_target``) from the dataset. At least one is required.
4. Project targets into the moment layout -> ``m_obs`` + ``presence`` mask.
   Downstream we work in the *present-moments* subspace so SNPE sees a
   dense ``x`` vector and doesn't have to learn to condition on NaN cells.
5. Orphan screen: SVD the moment Jacobian at the reference prior theta,
   restricted to present moments; flag parameters with trivial projection
   onto the identified subspace.
6. Build a prior-predictive pool (``n_train`` sims), filtered to present
   moments.
7. Calibrate a variance budget from the pool.
8. HM pre-shrink: ``n_waves`` history-matching waves narrow the prior to
   NROY around ``m_obs``; the accumulated NROY candidates become the SNPE
   training pool (backfilled to ``>= min_pool_size`` with fresh prior
   samples when pathologically tight).
9. Train SNPE on ``(theta_pool, x_pool)`` with wide prior bounds and
   ``sample_with='mcmc'`` (robust to small-N flow leakage).
10. Sample ``n_posterior_samples`` from the posterior at ``m_obs``.
11. Write ``posterior.parquet``, ``manifest.json``, ``orphan_warnings.json``
    under ``calibrations/{id}/``.
12. Auto-run PPC validator and write
    ``calibrations/{id}/validation/ppc.json``.

Validator auto-run scope
------------------------
Only PPC runs automatically. Recovery (T3.30) needs N-rounds of fresh
simulations; invariance needs two disjoint-regime refits. Both cost
N_calibrations times the base worker runtime and land on their own
endpoints, not here. The ``validation.py`` publish gate still requires
all three — a calibration with only PPC therefore reports PPC present,
publish gate 409 until the caller explicitly runs the others. That is
the design: surface which gates are outstanding rather than auto-pass.
"""

from __future__ import annotations

import io
import logging
import time
from dataclasses import dataclass
from typing import Any

import jax
import numpy as np
import pandas as pd
from abm.calibration.identifiability import parameter_names as flat_parameter_names
from abm.calibration.priors import hierarchical_prior_model
from abm.calibration.sbi import SNPEConfig, sample_posterior, train_snpe
from abm.calibration.smm.param_space import ParamSpace
from abm.io.adapter import build_kernel_inputs
from abm.io.object_store import ObjectStore
from abm.io.targets import load_brand_share_target, load_funnel_target
from abm.kernel.types import KernelConfig, KernelInputs
from abm.observation.moments import DEFAULT_SPEC
from abm.observation.target_projection import project_target_frames
from abm.validation.ppc import posterior_predictive_check
from abm.validation.report import ValidationReport

from ..calibration_pipeline import (
    OrphanScreen,
    build_prior_predictive_pool,
    hm_preshrink_pool,
    identify_orphan_parameters,
    prior_bounds,
    simulate_moments_full,
    variance_budget_from_pool,
)
from ..storage import load_config_bundle, load_dataset, write_dataframe_parquet, write_json

log = logging.getLogger("abm_worker.calibrations")


@dataclass(frozen=True)
class CalibrationRequest:
    calibration_id: str
    dataset_id: str
    config_id: str
    n_waves: int
    n_train: int
    n_posterior_samples: int
    hm_threshold: float
    orphan_threshold: float
    snpe_max_epochs: int
    seed: int


@dataclass(frozen=True)
class CalibrationResult:
    calibration_id: str
    posterior_key: str
    manifest_key: str
    n_present_moments: int
    n_orphan_parameters: int
    validation_keys: dict[str, str]


# ---------------------------------------------------------------------------
# Target loading
# ---------------------------------------------------------------------------


def _read_parquet_from_store(
    store: ObjectStore, key: str,
) -> pd.DataFrame | None:
    if not store.exists(key):
        return None
    return pd.read_parquet(io.BytesIO(store.get_bytes(key)))


def _load_targets(
    store: ObjectStore, dataset_id: str,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None, list[dict]]:
    """Load any present target frames and return validated + diagnostics.

    Missing frames are returned as ``None`` -- at least one must be present
    for calibration to proceed; the caller validates that.
    """
    prefix = f"datasets/{dataset_id}/"
    diagnostics: list[dict] = []

    sales = _read_parquet_from_store(store, prefix + "brand_sales_target.parquet")
    share_raw = _read_parquet_from_store(store, prefix + "brand_share_target.parquet")
    funnel_raw = _read_parquet_from_store(store, prefix + "funnel_target.parquet")

    share: pd.DataFrame | None = None
    funnel: pd.DataFrame | None = None
    if share_raw is not None:
        share, diags = load_brand_share_target(share_raw)
        diagnostics.extend(_diag_to_dict(d) for d in diags)
    if funnel_raw is not None:
        funnel, diags = load_funnel_target(funnel_raw)
        diagnostics.extend(_diag_to_dict(d) for d in diags)

    return sales, share, funnel, diagnostics


def _diag_to_dict(d: Any) -> dict:
    return {
        "severity": d.severity, "frame": d.frame, "code": d.code, "message": d.message,
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_calibration(
    *,
    request: CalibrationRequest,
    store: ObjectStore,
) -> CalibrationResult:
    """End-to-end target-frame calibration; returns the manifest key."""
    t0 = time.time()
    cal_id = request.calibration_id
    log.info("calibration %s: loading dataset + config", cal_id)

    ds = load_dataset(store, request.dataset_id)
    bundle = load_config_bundle(store, request.config_id)
    cfg, inputs = build_kernel_inputs(frames=ds.frames, bundle=bundle)

    sales, share, funnel, target_diags = _load_targets(store, request.dataset_id)
    if sales is None and share is None and funnel is None:
        raise ValueError(
            f"dataset {request.dataset_id!r} has no target frames "
            f"(brand_sales_target, brand_share_target, funnel_target). "
            "Calibration requires at least one."
        )

    projected = project_target_frames(
        cfg=cfg, sales=sales, share=share, funnel=funnel, spec=DEFAULT_SPEC,
    )
    m_obs_full = np.asarray(projected.moments.values, dtype=np.float64)
    presence_full = np.asarray(projected.presence, dtype=bool)
    n_present = int(presence_full.sum())
    if n_present == 0:
        raise ValueError(
            "target frames are present but projected to zero observed moments "
            "(possible brand/region/period mismatch with config)."
        )
    m_obs = m_obs_full[presence_full]
    log.info("calibration %s: %d observed moments (of %d)", cal_id, n_present, presence_full.size)

    priors = bundle.priors
    template = hierarchical_prior_model(jax.random.PRNGKey(request.seed), cfg, priors)
    space = ParamSpace.from_template(template)
    names = tuple(flat_parameter_names(space))
    D = space.dim

    # 1. Orphan screen restricted to present moments.
    screen = identify_orphan_parameters(
        cfg, inputs, space, priors, names,
        presence_mask=presence_full,
        threshold=request.orphan_threshold,
        seed=request.seed,
    )
    if screen.orphan_names:
        log.info(
            "calibration %s: %d/%d parameters orphaned given this dataset",
            cal_id, len(screen.orphan_names), D,
        )

    # 2. Prior predictive pool (filtered to present moments).
    log.info("calibration %s: simulating prior-predictive pool (n=%d)", cal_id, request.n_train)
    theta_pp, x_pp = build_prior_predictive_pool(
        cfg, inputs, space, priors,
        n=request.n_train, seed=request.seed,
        presence_mask=presence_full,
    )

    # 3. Variance budget from the pool.
    budget = variance_budget_from_pool(x_pp)

    # 4. HM pre-shrinkage (optional; disabled when n_waves == 0).
    if request.n_waves > 0:
        log.info(
            "calibration %s: HM pre-shrink (waves=%d, candidates/wave=%d)",
            cal_id, request.n_waves, request.n_train,
        )
        theta_pool, x_pool, nroy_final = hm_preshrink_pool(
            cfg, inputs, space, priors,
            x_obs=m_obs, budget=budget,
            n_waves=request.n_waves, n_per_wave=request.n_train,
            threshold=request.hm_threshold, seed=request.seed + 1,
            presence_mask=presence_full,
        )
    else:
        theta_pool, x_pool, nroy_final = theta_pp, x_pp, request.n_train

    # 5. SNPE training with wide prior bounds + MCMC sampling.
    low, high = prior_bounds(cfg, priors, space, seed=request.seed + 2)
    snpe_cfg = SNPEConfig(
        max_epochs=request.snpe_max_epochs,
        stop_after_epochs=30,
        sample_with="mcmc",
    )
    log.info("calibration %s: training SNPE (pool=%d)", cal_id, theta_pool.shape[0])
    t_train = time.time()
    posterior = train_snpe(
        theta_pool.astype(np.float32), x_pool.astype(np.float32),
        parameter_names=names, prior_low=low, prior_high=high,
        config=snpe_cfg, show_progress=False,
    )
    log.info("calibration %s: SNPE trained in %.1fs", cal_id, time.time() - t_train)

    # 6. Sample posterior at m_obs.
    log.info("calibration %s: sampling posterior (n=%d)", cal_id, request.n_posterior_samples)
    samples = sample_posterior(
        posterior, m_obs.astype(np.float32),
        n_samples=request.n_posterior_samples,
    )

    # 7. Artifacts.
    prefix = f"calibrations/{cal_id}/"
    posterior_key = prefix + "posterior.parquet"
    posterior_df = pd.DataFrame(samples, columns=list(names))
    write_dataframe_parquet(store, posterior_key, posterior_df)

    orphan_key = prefix + "orphan_warnings.json"
    write_json(store, orphan_key, _orphan_payload(screen))

    # 8. Auto-run PPC validator.
    validation_keys: dict[str, str] = {}
    try:
        ppc_report = _run_ppc(
            cfg=cfg, inputs=inputs, space=space,
            posterior_samples=samples,
            projected=projected,
            seed=request.seed + 7,
        )
        ppc_key = prefix + "validation/ppc.json"
        write_json(store, ppc_key, ppc_report.to_json_dict())
        validation_keys["ppc"] = ppc_key
        log.info("calibration %s: ppc %s", cal_id, "passed" if ppc_report.passed else "failed")
    except Exception as exc:  # noqa: BLE001
        log.warning("calibration %s: ppc validator crashed: %s", cal_id, exc)
        # Non-fatal -- calibration still succeeds; validator failure is surfaced
        # via missing validation/ppc.json and the GET /validation endpoint.

    # 9. Manifest.
    manifest_key = prefix + "manifest.json"
    manifest = {
        "calibration_id": cal_id,
        "dataset_id": request.dataset_id,
        "config_id": request.config_id,
        "n_parameters": D,
        "n_present_moments": n_present,
        "n_total_moments": int(presence_full.size),
        "n_waves": request.n_waves,
        "n_train": request.n_train,
        "n_posterior_samples": request.n_posterior_samples,
        "nroy_final": nroy_final,
        "pool_size_used": int(theta_pool.shape[0]),
        "snpe": {
            "max_epochs": snpe_cfg.max_epochs,
            "sample_with": snpe_cfg.sample_with,
            "density_estimator": snpe_cfg.density_estimator,
        },
        "target_diagnostics": target_diags,
        "orphan_parameters": list(screen.orphan_names),
        "n_orphan_parameters": len(screen.orphan_names),
        "orphan_threshold": screen.threshold,
        "wall_seconds": round(time.time() - t0, 2),
        "artifacts": {
            "posterior": posterior_key,
            "orphan_warnings": orphan_key,
            **{f"validation_{k}": v for k, v in validation_keys.items()},
        },
    }
    write_json(store, manifest_key, manifest)

    return CalibrationResult(
        calibration_id=cal_id,
        posterior_key=posterior_key,
        manifest_key=manifest_key,
        n_present_moments=n_present,
        n_orphan_parameters=len(screen.orphan_names),
        validation_keys=validation_keys,
    )


def _orphan_payload(screen: OrphanScreen) -> dict:
    return {
        "note": (
            "Parameters flagged as structurally unidentified given the "
            "observed moments for this dataset. Their posterior precision "
            "is a property of the flow's prior, not of the data."
        ),
        "threshold": screen.threshold,
        "n_present_moments": screen.n_present_moments,
        "orphan_parameters": list(screen.orphan_names),
        "sensitivity": screen.sensitivity,
    }


def _run_ppc(
    *,
    cfg: KernelConfig,
    inputs: KernelInputs,
    space: ParamSpace,
    posterior_samples: np.ndarray,
    projected,
    seed: int,
) -> ValidationReport:
    """Posterior-predictive check: observed moments inside sim envelope."""
    from abm.observation.moments import Moments, project_kernel_output

    key = jax.random.PRNGKey(seed)

    def sim_fn(params) -> Moments:
        return project_kernel_output(
            _run_kernel_cached(cfg, inputs, params, key),
            cfg, DEFAULT_SPEC,
        )

    return posterior_predictive_check(
        posterior_samples_flat=posterior_samples,
        sim_fn=sim_fn,
        space=space,
        m_obs=projected.moments,
        presence=np.asarray(projected.presence),
        max_samples=min(60, posterior_samples.shape[0]),
    )


def _run_kernel_cached(cfg, inputs, params, key):
    """Local indirection so the ``from .. import`` heavy imports don't reappear."""
    from abm.kernel.kernel import run_kernel
    return run_kernel(cfg, inputs, params, key)


__all__ = [
    "CalibrationRequest",
    "CalibrationResult",
    "run_calibration",
]
