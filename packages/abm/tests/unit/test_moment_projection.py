"""Tests for the observation-layer moment projection.

Covers both halves of the decoupling: simulated-side (project_kernel_output)
and observed-side (project_target_frames) must produce equal-length flat
vectors with matching block layout, so SMM can difference them directly.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from abm.kernel.types import (
    ChoiceParams,
    HierarchicalParams,
    KernelConfig,
    KernelInputs,
    KernelOutput,
    MediaResponseParams,
    Params,
    StateParams,
)
from abm.kernel.kernel import run_kernel
from abm.observation import (
    DEFAULT_MOMENT_BLOCKS,
    MomentSpec,
    project_kernel_output,
    project_target_frames,
)


def _cfg(T: int = 4, B: int = 2, R: int = 1) -> KernelConfig:
    return KernelConfig(
        horizon=T,
        time_step="week",
        n_brands=B,
        n_regions=R,
        n_products=1,
        n_channels=2,
        n_agents=3,
        n_macro=1,
        brand_names=tuple(f"b{i}" for i in range(B)),
        region_names=tuple(f"r{i}" for i in range(R)),
        product_names=("default",),
        channel_names=("tv", "digital"),
    )


def _synthetic_output(cfg: KernelConfig) -> KernelOutput:
    T, B, R = cfg.horizon, cfg.n_brands, cfg.n_regions
    # Distinct values per (t, b, r) so we can assert ordering in the flattened
    # vector — t*100 + b*10 + r.
    base = (
        jnp.arange(T)[:, None, None] * 100
        + jnp.arange(B)[None, :, None] * 10
        + jnp.arange(R)[None, None, :]
    ).astype(jnp.float32)
    return KernelOutput(
        brand_sales=base,
        share=base / 1000.0,
        awareness_segment=base / 2000.0,
        consideration_segment=base / 3000.0,
        purchase_intent_segment=base / 4000.0,
        exposure_adstocked=jnp.zeros((T, B, R, cfg.n_channels)),
    )


class TestMomentSpec:
    def test_default_set_is_stable(self) -> None:
        assert DEFAULT_MOMENT_BLOCKS == (
            "brand_sales",
            "brand_share",
            "funnel_awareness",
            "funnel_consideration",
            "funnel_purchase",
        )

    def test_unknown_block_rejected(self) -> None:
        with pytest.raises(ValueError, match="Unknown moment blocks"):
            MomentSpec(blocks=("brand_sales", "not_a_block"))

    def test_duplicate_block_rejected(self) -> None:
        with pytest.raises(ValueError, match="Duplicate"):
            MomentSpec(blocks=("brand_sales", "brand_sales"))


class TestSimulatedProjection:
    def test_shape_and_block_layout(self) -> None:
        cfg = _cfg(T=3, B=2, R=1)
        out = _synthetic_output(cfg)
        m = project_kernel_output(out, cfg)
        expected_per_block = cfg.horizon * cfg.n_brands * cfg.n_regions
        assert m.size == expected_per_block * len(DEFAULT_MOMENT_BLOCKS)
        # Block boundaries contiguous, cover the vector
        offsets = [b[1] for b in m.block_spec]
        assert offsets == [expected_per_block * i for i in range(len(DEFAULT_MOMENT_BLOCKS))]
        # Block slicing returns the right array
        sales_block = m.block("brand_sales")
        np.testing.assert_array_equal(sales_block, out.brand_sales.reshape(-1))

    def test_c_order_flattening(self) -> None:
        cfg = _cfg(T=2, B=2, R=1)
        out = _synthetic_output(cfg)
        m = project_kernel_output(out, cfg, MomentSpec(blocks=("brand_sales",)))
        # t=0,b=0,r=0 → 0; t=0,b=1,r=0 → 10; t=1,b=0,r=0 → 100; t=1,b=1,r=0 → 110
        np.testing.assert_array_equal(m.values, jnp.array([0.0, 10.0, 100.0, 110.0]))

    def test_names_align_with_values(self) -> None:
        cfg = _cfg(T=2, B=2, R=1)
        out = _synthetic_output(cfg)
        m = project_kernel_output(out, cfg, MomentSpec(blocks=("brand_sales",)))
        assert len(m.names) == m.size
        assert m.names[0] == "brand_sales[t=0,b=b0,r=r0]"
        assert m.names[-1] == "brand_sales[t=1,b=b1,r=r0]"

    def test_subset_of_blocks(self) -> None:
        cfg = _cfg()
        out = _synthetic_output(cfg)
        m = project_kernel_output(
            out, cfg, MomentSpec(blocks=("brand_sales", "brand_share"))
        )
        assert m.block_names() == ("brand_sales", "brand_share")
        assert m.size == 2 * cfg.horizon * cfg.n_brands * cfg.n_regions


class TestObservedProjection:
    def _build_target_frames(
        self, cfg: KernelConfig
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        rows_sales = []
        rows_share = []
        rows_funnel = []
        for t in range(cfg.horizon):
            for bi, bn in enumerate(cfg.brand_names):
                for ri, rn in enumerate(cfg.region_names):
                    v = t * 100 + bi * 10 + ri
                    rows_sales.append(dict(period=t, brand=bn, region=rn, sales=v))
                    rows_share.append(
                        dict(period=t, brand=bn, region=rn, share=v / 1000.0)
                    )
                    for state_var, denom in (
                        ("awareness", 2000.0),
                        ("consideration", 3000.0),
                        ("purchase_intent", 4000.0),
                    ):
                        rows_funnel.append(
                            dict(
                                period=t,
                                brand=bn,
                                region=rn,
                                state_var=state_var,
                                value=v / denom,
                            )
                        )
        return (
            pd.DataFrame(rows_sales),
            pd.DataFrame(rows_share),
            pd.DataFrame(rows_funnel),
        )

    def test_aligns_with_simulated_layout(self) -> None:
        cfg = _cfg(T=3, B=2, R=1)
        out = _synthetic_output(cfg)
        m_sim = project_kernel_output(out, cfg)
        sales, share, funnel = self._build_target_frames(cfg)
        proj = project_target_frames(
            cfg=cfg, sales=sales, share=share, funnel=funnel
        )
        # Same size, same names, same block layout
        assert proj.moments.size == m_sim.size
        assert proj.moments.names == m_sim.names
        assert proj.moments.block_spec == m_sim.block_spec
        # Values match (we constructed frames to mirror the synthetic output)
        np.testing.assert_allclose(proj.moments.values, m_sim.values, rtol=1e-6)
        assert bool(proj.presence.all())

    def test_missing_rows_marked_absent(self) -> None:
        cfg = _cfg(T=3, B=2, R=1)
        sales = pd.DataFrame(
            {
                # Only (t=0, b=b0) present — rest missing
                "period": [0],
                "brand": ["b0"],
                "region": ["r0"],
                "sales": [42.0],
            }
        )
        proj = project_target_frames(
            cfg=cfg, sales=sales, spec=MomentSpec(blocks=("brand_sales",))
        )
        assert proj.moments.size == 6  # T*B*R
        assert int(proj.presence.sum()) == 1
        present_vals = proj.moments.values[proj.presence]
        np.testing.assert_array_equal(present_vals, jnp.array([42.0]))

    def test_none_frame_produces_fully_absent_block(self) -> None:
        cfg = _cfg()
        proj = project_target_frames(
            cfg=cfg, spec=MomentSpec(blocks=("brand_sales",))
        )
        assert bool((~proj.presence).all())
        assert bool(jnp.isnan(proj.moments.values).all())

    def test_unknown_brand_row_silently_dropped(self) -> None:
        cfg = _cfg(T=2, B=2, R=1)
        sales = pd.DataFrame(
            {
                "period": [0, 0],
                "brand": ["b0", "UNKNOWN"],
                "region": ["r0", "r0"],
                "sales": [1.0, 999.0],
            }
        )
        proj = project_target_frames(
            cfg=cfg, sales=sales, spec=MomentSpec(blocks=("brand_sales",))
        )
        # Only one presence bit (for b0); 999.0 never makes it in
        assert int(proj.presence.sum()) == 1
        assert 999.0 not in np.array(proj.moments.values[proj.presence])


class TestIntegrationWithKernel:
    def _params(self, cfg: KernelConfig) -> Params:
        B, R, K, M = cfg.n_brands, cfg.n_regions, cfg.n_channels, cfg.n_macro
        return Params(
            state=StateParams(
                awareness_decay=jnp.asarray(0.6),
                consideration_gain=jnp.asarray(0.4),
                purchase_gain=jnp.asarray(0.3),
                fatigue_saturation=jnp.asarray(1.0),
            ),
            choice=ChoiceParams(
                mnl_scale=jnp.asarray(1.0),
                outside_option_intercept=jnp.asarray(0.0),
            ),
            media_response=MediaResponseParams(
                adstock_decay=jnp.full((B, K), 0.5),
                hill_shape=jnp.full((B, K), 1.5),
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

    def test_real_kernel_output_projects(self) -> None:
        import jax

        cfg = _cfg(T=4, B=2, R=1)
        inputs = KernelInputs(
            media_spend=jnp.ones((cfg.horizon, cfg.n_brands, cfg.n_regions, cfg.n_channels)),
            pricing=jnp.ones((cfg.horizon, cfg.n_brands, cfg.n_regions)),
            external_factors=jnp.zeros((cfg.horizon, cfg.n_macro)),
            agent_region_idx=jnp.zeros((cfg.n_agents,), dtype=jnp.int32),
            agent_segment_idx=jnp.zeros((cfg.n_agents,), dtype=jnp.int32),
            agent_channel_prefs=jnp.ones((cfg.n_agents, cfg.n_channels)) / cfg.n_channels,
            agent_brand_affinity=jnp.ones((cfg.n_agents, cfg.n_brands)) / cfg.n_brands,
        )
        out = run_kernel(cfg, inputs, self._params(cfg), jax.random.key(0))
        m = project_kernel_output(out, cfg)
        assert m.values.shape == (
            cfg.horizon * cfg.n_brands * cfg.n_regions * len(DEFAULT_MOMENT_BLOCKS),
        )
        assert jnp.all(jnp.isfinite(m.values))
