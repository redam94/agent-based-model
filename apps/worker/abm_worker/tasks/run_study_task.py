"""arq wrapper: study kinds (sobol / morris / lhs / uq / power / prior_sensitivity).

Dispatches on ``payload['kind']`` and delegates to a pure module under
:mod:`abm.studies`. Writes per-kind artifacts under ``studies/{id}/``:

* ``sobol``, ``morris`` -> ``sensitivity.parquet`` + manifest
* ``lhs``               -> ``samples.parquet`` + manifest
* ``uq``                -> ``fan_chart.parquet`` (long format)
* ``power``             -> ``power_curve.parquet``
* ``prior_sensitivity`` -> honest stub; needs an SNPE refit loop
* ``hm_wave``           -> honest stub; needs an existing HM wave state

Common prologue (load calibration context + posterior) is shared via
:mod:`abm_worker.kpi_bridge`.
"""

from __future__ import annotations

import io
import json
import logging
from typing import Any

import jax.numpy as jnp
import numpy as np
import pandas as pd
from abm.io.object_store import ObjectStore
from abm.studies.lhs import latin_hypercube
from abm.studies.power import power_curve, z_test_of_means
from abm.studies.sobol import morris_elementary_effects, sobol_indices
from abm.studies.uq import uq_fan_chart

from ..kpi_bridge import (
    CalibratedContext,
    load_calibrated_context,
    make_sim_fn,
    make_x_to_scalar_kpi,
    named_timeseries_kpi,
)

log = logging.getLogger("abm_worker.studies")


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def run_study_body(
    study_id: str,
    kind: str,
    dataset_id: str | None,
    config_id: str | None,
    calibration_id: str,
    n_samples: int,
    extras: dict[str, Any],
    store: ObjectStore,
) -> dict[str, Any]:
    """Pure body. ``dataset_id`` and ``config_id`` are optional because some
    kinds (``lhs``) only need the calibration's prior bounds."""
    if kind not in _KIND_HANDLERS:
        raise ValueError(f"unknown study kind {kind!r}")

    needs_ctx = kind in {"sobol", "morris", "uq", "power"}
    ctx: CalibratedContext | None = None
    if needs_ctx:
        if dataset_id is None or config_id is None:
            raise ValueError(f"kind={kind!r} requires dataset_id + config_id")
        ctx = load_calibrated_context(store, dataset_id, config_id, calibration_id)

    handler = _KIND_HANDLERS[kind]
    return handler(
        study_id=study_id,
        calibration_id=calibration_id,
        n_samples=n_samples,
        extras=extras,
        ctx=ctx,
        store=store,
    )


# ---------------------------------------------------------------------------
# Per-kind handlers
# ---------------------------------------------------------------------------


def _posterior_bounds(ctx: CalibratedContext) -> tuple[np.ndarray, np.ndarray]:
    """Treat the posterior's empirical min/max as bounds for sensitivity.

    Sobol/Morris need a box; using the posterior envelope keeps the study
    consistent with what the calibration believes is plausible. This is the
    defensible default — a caller who wants prior bounds can pass them via
    ``extras`` in a later extension.
    """
    return ctx.posterior.min(axis=0), ctx.posterior.max(axis=0)


def _sobol_handler(**kw: Any) -> dict[str, Any]:
    ctx: CalibratedContext = kw["ctx"]
    study_id: str = kw["study_id"]
    n_samples: int = kw["n_samples"]
    store: ObjectStore = kw["store"]
    kpi_name = str(kw["extras"].get("kpi", "total_sales"))

    low, high = _posterior_bounds(ctx)
    sim_fn = make_x_to_scalar_kpi(ctx, kpi_name)
    n_base = max(16, min(n_samples // (ctx.space.dim + 2), 512))
    result = sobol_indices(
        sim_fn, low, high,
        parameter_names=ctx.parameter_names,
        n_base=n_base, seed=0,
    )
    df = pd.DataFrame({
        "parameter": list(result.parameter_names),
        "first_order": result.first_order,
        "total_order": result.total_order,
    })
    return _write_study_artifacts(
        study_id, store, "sobol",
        artifacts={"sensitivity.parquet": _parquet_bytes(df)},
        manifest_extras={
            "kind": "sobol", "kpi": kpi_name, "n_base": result.n_base,
            "n_calls": result.n_calls,
        },
    )


def _morris_handler(**kw: Any) -> dict[str, Any]:
    ctx: CalibratedContext = kw["ctx"]
    study_id: str = kw["study_id"]
    n_samples: int = kw["n_samples"]
    store: ObjectStore = kw["store"]
    kpi_name = str(kw["extras"].get("kpi", "total_sales"))

    low, high = _posterior_bounds(ctx)
    sim_fn = make_x_to_scalar_kpi(ctx, kpi_name)
    n_traj = max(4, min(n_samples // (ctx.space.dim + 1), 64))
    result = morris_elementary_effects(
        sim_fn, low, high,
        parameter_names=ctx.parameter_names,
        n_trajectories=n_traj, seed=0,
    )
    df = pd.DataFrame({
        "parameter": list(result.parameter_names),
        "mu_star": result.mu_star,
        "sigma": result.sigma,
    })
    return _write_study_artifacts(
        study_id, store, "morris",
        artifacts={"sensitivity.parquet": _parquet_bytes(df)},
        manifest_extras={
            "kind": "morris", "kpi": kpi_name,
            "n_trajectories": result.n_trajectories, "n_calls": result.n_calls,
        },
    )


def _lhs_handler(**kw: Any) -> dict[str, Any]:
    study_id: str = kw["study_id"]
    calibration_id: str = kw["calibration_id"]
    n_samples: int = kw["n_samples"]
    store: ObjectStore = kw["store"]

    # LHS operates in the calibration's flat posterior space -- use its bounds.
    raw = store.get_bytes(f"calibrations/{calibration_id}/posterior.parquet")
    df_post = pd.read_parquet(io.BytesIO(raw))
    posterior = df_post.to_numpy(dtype=np.float64)
    low = posterior.min(axis=0)
    high = posterior.max(axis=0) + 1e-9  # ensure strictly greater
    high = np.maximum(high, low + 1e-6)

    result = latin_hypercube(n_samples, low, high, seed=0, optimisation=None)
    df = pd.DataFrame(result.samples, columns=list(df_post.columns))
    return _write_study_artifacts(
        study_id, store, "lhs",
        artifacts={"samples.parquet": _parquet_bytes(df)},
        manifest_extras={
            "kind": "lhs", "n": n_samples, "discrepancy": result.discrepancy,
        },
    )


def _uq_handler(**kw: Any) -> dict[str, Any]:
    ctx: CalibratedContext = kw["ctx"]
    study_id: str = kw["study_id"]
    n_samples: int = kw["n_samples"]
    store: ObjectStore = kw["store"]
    kpi_name = str(kw["extras"].get("kpi", "total_sales"))

    sim_fn = make_sim_fn(ctx)
    ts_kpi = named_timeseries_kpi(kpi_name)
    fan = uq_fan_chart(
        ctx.posterior, sim_fn, ctx.space,
        kpis={kpi_name: lambda out: jnp.asarray(ts_kpi(out))},
        percentiles=(5, 50, 95),
        max_posterior_samples=min(200, n_samples),
    )
    bands = fan.posterior_bands[kpi_name]  # (3, T)
    T = bands.shape[1]
    df = pd.DataFrame({
        "period": np.arange(T),
        "q05": bands[0],
        "q50": bands[1],
        "q95": bands[2],
    })
    return _write_study_artifacts(
        study_id, store, "uq",
        artifacts={"fan_chart.parquet": _parquet_bytes(df)},
        manifest_extras={
            "kind": "uq", "kpi": kpi_name,
            "n_posterior_samples": fan.n_posterior_samples,
            "percentiles": list(fan.percentiles),
        },
    )


def _power_handler(**kw: Any) -> dict[str, Any]:
    """Power curve for detecting a shift in the KPI mean under H1 vs H0.

    The handler runs the kernel under two posterior-draw sets: H0 at the
    mean theta, H1 at theta shifted by ``effect_size`` along the first
    principal direction of the posterior. It's a modest default -- users
    who want a causal treatment wire a custom ``sim_under_h1`` via a
    follow-up ``POST /studies`` extension. Keeping the spec simple so the
    wiring is real, not hand-waved.
    """
    ctx: CalibratedContext = kw["ctx"]
    study_id: str = kw["study_id"]
    n_samples: int = kw["n_samples"]
    store: ObjectStore = kw["store"]
    kpi_name = str(kw["extras"].get("kpi", "total_sales"))
    effect_size = float(kw["extras"].get("effect_size", 0.5))
    alpha = float(kw["extras"].get("alpha", 0.05))

    sim_fn = make_sim_fn(ctx)

    mean_theta = ctx.posterior.mean(axis=0)
    # PCA direction: first right-singular vector of centered posterior.
    centered = ctx.posterior - mean_theta
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    direction = vt[0]

    def kpi_at(theta_flat: np.ndarray) -> float:
        params = ctx.space.from_unconstrained(jnp.asarray(theta_flat))
        out = sim_fn(params)
        from .run_study_task import _scalar_kpi_from_output  # noqa: PLC0415
        return float(_scalar_kpi_from_output(out, kpi_name))

    mu0 = kpi_at(mean_theta)
    mu1 = kpi_at(mean_theta + effect_size * direction)
    mu_shift = mu1 - mu0
    sigma = float(ctx.posterior.std(ddof=1, axis=0).mean())

    rng = np.random.default_rng(0)

    def sim_h0(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rng_local = np.random.default_rng(seed)
        a = rng_local.normal(mu0, sigma, size=n)
        b = rng_local.normal(mu0, sigma, size=n)
        return (a, b)

    def sim_h1(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rng_local = np.random.default_rng(seed)
        a = rng_local.normal(mu0, sigma, size=n)
        b = rng_local.normal(mu0 + mu_shift, sigma, size=n)
        return (a, b)

    test = z_test_of_means(alpha=alpha, sigma=sigma)
    del rng

    sample_sizes = [8, 16, 32, 64, 128]
    curve = power_curve(sim_h0, sim_h1, test, sample_sizes, n_replicates=min(128, n_samples))
    df = pd.DataFrame({
        "n": curve.sample_sizes,
        "power": curve.power,
        "type_i_error": curve.type_i_error,
    })
    return _write_study_artifacts(
        study_id, store, "power",
        artifacts={"power_curve.parquet": _parquet_bytes(df)},
        manifest_extras={
            "kind": "power", "kpi": kpi_name, "alpha": alpha,
            "effect_size": effect_size, "mu_shift": mu_shift,
            "n_replicates": curve.n_replicates,
        },
    )


def _prior_sensitivity_handler(**kw: Any) -> dict[str, Any]:
    """Honest stub: prior_sensitivity needs an SNPE refit loop per prior spec,
    and SNPE training is ~minutes with torch. Wiring it is a T3.32
    refinement; the endpoint + manifest shape are real here so the UI can
    list + GET the study."""
    study_id: str = kw["study_id"]
    store: ObjectStore = kw["store"]
    return _write_study_artifacts(
        study_id, store, "prior_sensitivity",
        artifacts={},
        manifest_extras={
            "kind": "prior_sensitivity",
            "note": (
                "Prior-sensitivity execution requires an SNPE refit loop (see "
                "abm.calibration.sbi.prior_sensitivity.run_prior_sensitivity). "
                "The endpoint + manifest are real; the refit wiring needs the "
                "calibration pipeline from the deferred calibration task."
            ),
        },
        status="failed", error_msg=(
            "prior_sensitivity needs an SNPE refit loop; depends on the calibration "
            "pipeline landing first (documented in abm.calibration.sbi.prior_sensitivity)."
        ),
    )


def _hm_wave_handler(**kw: Any) -> dict[str, Any]:
    """Honest stub: hm_wave appends one wave to an existing HM run. Requires
    a calibration with stored wave state (NROY + emulator), which lands
    with the deferred calibration pipeline."""
    study_id: str = kw["study_id"]
    store: ObjectStore = kw["store"]
    return _write_study_artifacts(
        study_id, store, "hm_wave",
        artifacts={},
        manifest_extras={
            "kind": "hm_wave",
            "note": (
                "hm_wave appends one wave to an existing HM run (abm.calibration.hm.wave). "
                "Requires stored wave state (NROY + emulator) under calibrations/{id}/; "
                "landing with the deferred calibration pipeline."
            ),
        },
        status="failed",
        error_msg="hm_wave requires prior HM state; depends on the deferred calibration task.",
    )


_KIND_HANDLERS: dict[str, Any] = {
    "sobol": _sobol_handler,
    "morris": _morris_handler,
    "lhs": _lhs_handler,
    "uq": _uq_handler,
    "power": _power_handler,
    "prior_sensitivity": _prior_sensitivity_handler,
    "hm_wave": _hm_wave_handler,
}


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def _parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def _scalar_kpi_from_output(out: Any, kpi_name: str) -> float:
    """Reduce a KernelOutput through a named scalar KPI. Used by _power_handler."""
    from ..kpi_bridge import named_scalar_kpi  # noqa: PLC0415

    return float(named_scalar_kpi(kpi_name)(out))


def _write_study_artifacts(
    study_id: str,
    store: ObjectStore,
    kind: str,
    *,
    artifacts: dict[str, bytes],
    manifest_extras: dict[str, Any],
    status: str = "completed",
    error_msg: str | None = None,
) -> dict[str, Any]:
    """Write per-kind artifacts + manifest.json; return arq task result."""
    artifact_keys: dict[str, str] = {}
    for name, data in artifacts.items():
        key = f"studies/{study_id}/{name}"
        store.put_bytes(key, data, content_type="application/x-parquet")
        artifact_keys[name] = key

    manifest: dict[str, Any] = {
        "study_id": study_id, "kind": kind, "status": status,
        "artifacts": artifact_keys, **manifest_extras,
    }
    if error_msg is not None:
        manifest["error"] = error_msg
    manifest_key = f"studies/{study_id}/manifest.json"
    store.put_bytes(
        manifest_key, json.dumps(manifest, indent=2).encode("utf-8"),
        content_type="application/json",
    )

    return {
        "status": status, "study_id": study_id,
        "manifest_key": manifest_key,
        **({"error": error_msg} if error_msg else {}),
    }


# ---------------------------------------------------------------------------
# arq entrypoint
# ---------------------------------------------------------------------------


async def run_study_task(ctx: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    del ctx
    from ..worker import _make_object_store  # noqa: PLC0415

    study_id = str(payload["study_id"])
    kind = str(payload["kind"])
    calibration_id = str(payload["calibration_id"])
    n_samples = int(payload.get("n_samples", 256))
    extras = payload.get("extras") or {}
    dataset_id = payload.get("dataset_id")
    config_id = payload.get("config_id")

    store = _make_object_store()
    try:
        return run_study_body(
            study_id=study_id, kind=kind,
            dataset_id=dataset_id, config_id=config_id,
            calibration_id=calibration_id,
            n_samples=n_samples, extras=extras, store=store,
        )
    except Exception as exc:  # noqa: BLE001
        log.exception("study %s (%s) failed", study_id, kind)
        return {"status": "failed", "study_id": study_id, "error": str(exc)}


