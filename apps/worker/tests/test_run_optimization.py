"""End-to-end test for ``run_optimization`` against LocalObjectStore (T5.10)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from abm.calibration.smm import ParamSpace
from abm.io.object_store import LocalObjectStore
from abm.kernel.types import (
    ChoiceParams,
    HierarchicalParams,
    KernelConfig,
    MediaResponseParams,
    Params,
    StateParams,
)
from abm.optimization import BestMeanConfig
from abm_worker.tasks.run_optimization import (
    OptimizationRequest,
    run_optimization,
)


def _cfg() -> KernelConfig:
    return KernelConfig(
        horizon=3, time_step="week",
        n_brands=2, n_regions=1, n_products=1, n_channels=2,
        n_agents=2, n_macro=1,
        brand_names=("a", "b"),
        region_names=("r0",),
        product_names=("default",),
        channel_names=("tv", "digital"),
    )


def _params(cfg: KernelConfig) -> Params:
    B, R, K, M = cfg.n_brands, cfg.n_regions, cfg.n_channels, cfg.n_macro
    return Params(
        state=StateParams(
            awareness_decay=jnp.asarray(0.5),
            consideration_gain=jnp.asarray(0.3),
            purchase_gain=jnp.asarray(0.2),
            fatigue_saturation=jnp.asarray(1.0),
        ),
        choice=ChoiceParams(
            mnl_scale=jnp.asarray(1.0),
            outside_option_intercept=jnp.asarray(0.0),
        ),
        media_response=MediaResponseParams(
            adstock_decay=jnp.full((B, K), 0.5),
            hill_shape=jnp.full((B, K), 1.0),
            hill_half_sat=jnp.full((B, K), 1.0),
        ),
        hierarchical=HierarchicalParams(
            purchase_gain_brand_offset=jnp.zeros((B,)),
            purchase_gain_region_offset=jnp.zeros((R,)),
            purchase_gain_brand_pool_sd=jnp.asarray(0.1),
            purchase_gain_region_pool_sd=jnp.asarray(0.1),
        ),
        macro_kappa=jnp.zeros((M,)),
    )


def _parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


@pytest.fixture
def local_store(tmp_path: Path) -> LocalObjectStore:
    return LocalObjectStore(root=tmp_path / "obj")


@pytest.fixture
def seeded_posterior(local_store: LocalObjectStore):
    cfg = _cfg()
    space = ParamSpace.from_template(_params(cfg))
    x = np.asarray(space.to_unconstrained(_params(cfg)))
    rng = np.random.default_rng(0)
    samples = x[None, :] + 0.05 * rng.standard_normal((20, space.dim))
    from abm.calibration.identifiability import parameter_names
    df = pd.DataFrame(samples, columns=list(parameter_names(space)))
    local_store.put_bytes(
        "calibrations/cal-1/posterior.parquet",
        _parquet_bytes(df),
        content_type="application/x-parquet",
    )
    return cfg, space


class TestRunOptimization:
    def test_writes_allocation_and_manifest(
        self, local_store: LocalObjectStore, seeded_posterior
    ) -> None:
        cfg, space = seeded_posterior

        # Synthetic KPI: prefers cell 0 (independent of theta)
        def kpi_fn(alloc, params):  # type: ignore[no-untyped-def]
            return 3.0 * alloc[0] + 1.0 * alloc[1]

        req = OptimizationRequest(
            optimization_id="opt-1",
            calibration_id="cal-1",
            n_alloc=2,
            total_budget=100.0,
            code_version="v1",
        )
        result = run_optimization(
            req, local_store, space, kpi_fn,
            config=BestMeanConfig(max_iter=60, lr=0.1, n_posterior_samples=5),
        )

        # Allocation parquet
        raw = local_store.get_bytes(result.allocation_key)
        df = pd.read_parquet(io.BytesIO(raw))
        assert df.shape == (1, 2)
        np.testing.assert_allclose(df.values.sum(), 100.0, rtol=1e-3)
        assert df.values[0, 0] > df.values[0, 1]

        # Worst-case-bound JSON
        wcb = json.loads(local_store.get_bytes(result.worst_case_bound_key))
        assert "expected_kpi" in wcb
        assert wcb["total_budget"] == 100.0
        # No NROY supplied -> no nroy_kpi_* keys
        assert "nroy_kpi_min" not in wcb

        # Manifest
        mani = json.loads(local_store.get_bytes(result.manifest_key))
        assert mani["optimization_id"] == "opt-1"
        assert mani["artifacts"]["allocation"] == result.allocation_key
        assert mani["code_version"] == "v1"

    def test_with_nroy_samples_reports_kpi_span(
        self, local_store: LocalObjectStore, seeded_posterior
    ) -> None:
        cfg, space = seeded_posterior
        rng = np.random.default_rng(1)
        x = np.asarray(space.to_unconstrained(_params(cfg)))
        nroy = x[None, :] + 0.2 * rng.standard_normal((15, space.dim))
        from abm.calibration.identifiability import parameter_names
        ndf = pd.DataFrame(nroy, columns=list(parameter_names(space)))
        local_store.put_bytes(
            "calibrations/cal-1/nroy.parquet", _parquet_bytes(ndf),
            content_type="application/x-parquet",
        )

        def kpi_fn(alloc, params):  # type: ignore[no-untyped-def]
            return 2.0 * alloc[0] + alloc[1]

        req = OptimizationRequest(
            optimization_id="opt-nroy",
            calibration_id="cal-1",
            n_alloc=2,
            total_budget=20.0,
            code_version="v1",
            nroy_samples_key="calibrations/cal-1/nroy.parquet",
        )
        result = run_optimization(
            req, local_store, space, kpi_fn,
            config=BestMeanConfig(max_iter=40, lr=0.1, n_posterior_samples=5),
        )
        wcb = json.loads(local_store.get_bytes(result.worst_case_bound_key))
        assert "nroy_kpi_min" in wcb
        assert "nroy_kpi_max" in wcb
        assert wcb["nroy_kpi_min"] <= wcb["nroy_kpi_max"]
        assert wcb["n_nroy_samples"] == 15
