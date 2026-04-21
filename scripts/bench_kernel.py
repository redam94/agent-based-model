"""Kernel benchmarks.

Run as::

    uv run --package abm python scripts/bench_kernel.py

Produces a table of (T, N, B, R, K) vs wall-clock on CPU. First call pays
JIT compile cost; steady-state time is the value of interest.

Writes a machine-readable JSON table (so we can diff across runs) and
prints a formatted summary.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "packages" / "abm" / "src"))

from abm.kernel.kernel import run_kernel  # noqa: E402
from abm.kernel.types import (  # noqa: E402
    ChoiceParams,
    HierarchicalParams,
    KernelConfig,
    KernelInputs,
    MediaResponseParams,
    Params,
    StateParams,
)


def _cfg(T: int, N: int, B: int = 3, R: int = 2, K: int = 4, M: int = 1) -> KernelConfig:
    return KernelConfig(
        horizon=T,
        time_step="week",
        n_brands=B,
        n_regions=R,
        n_products=1,
        n_channels=K,
        n_agents=N,
        n_macro=M,
        brand_names=tuple(f"b_{i}" for i in range(B)),
        region_names=tuple(f"r_{i}" for i in range(R)),
        product_names=("default",),
        channel_names=tuple(f"c_{i}" for i in range(K)),
    )


def _inputs(cfg: KernelConfig) -> KernelInputs:
    T, B, R, K, N, M = (
        cfg.horizon,
        cfg.n_brands,
        cfg.n_regions,
        cfg.n_channels,
        cfg.n_agents,
        cfg.n_macro,
    )
    return KernelInputs(
        media_spend=jnp.ones((T, B, R, K), dtype=jnp.float32),
        pricing=jnp.ones((T, B, R), dtype=jnp.float32),
        external_factors=jnp.zeros((T, M), dtype=jnp.float32),
        agent_region_idx=(jnp.arange(N) % R).astype(jnp.int32),
        agent_segment_idx=jnp.zeros((N,), dtype=jnp.int32),
        agent_channel_prefs=jnp.ones((N, K), dtype=jnp.float32) / K,
        agent_brand_affinity=jnp.ones((N, B), dtype=jnp.float32) / B,
    )


def _params(cfg: KernelConfig) -> Params:
    B, R, K, M = cfg.n_brands, cfg.n_regions, cfg.n_channels, cfg.n_macro
    return Params(
        state=StateParams(
            awareness_decay=jnp.asarray(0.6, dtype=jnp.float32),
            consideration_gain=jnp.asarray(0.4, dtype=jnp.float32),
            purchase_gain=jnp.asarray(0.3, dtype=jnp.float32),
            fatigue_saturation=jnp.asarray(1.0, dtype=jnp.float32),
        ),
        choice=ChoiceParams(
            mnl_scale=jnp.asarray(1.0, dtype=jnp.float32),
            outside_option_intercept=jnp.asarray(0.0, dtype=jnp.float32),
        ),
        media_response=MediaResponseParams(
            adstock_decay=jnp.full((B, K), 0.5, dtype=jnp.float32),
            hill_shape=jnp.full((B, K), 1.5, dtype=jnp.float32),
            hill_half_sat=jnp.full((B, K), 1.0, dtype=jnp.float32),
        ),
        hierarchical=HierarchicalParams(
            purchase_gain_brand_offset=jnp.zeros((B,), dtype=jnp.float32),
            purchase_gain_region_offset=jnp.zeros((R,), dtype=jnp.float32),
            purchase_gain_brand_pool_sd=jnp.asarray(0.1, dtype=jnp.float32),
            purchase_gain_region_pool_sd=jnp.asarray(0.1, dtype=jnp.float32),
        ),
        macro_kappa=jnp.zeros((M,), dtype=jnp.float32),
    )


def bench_one(T: int, N: int, n_warmup: int = 1, n_repeat: int = 5) -> dict[str, float]:
    cfg = _cfg(T, N)
    inputs, params = _inputs(cfg), _params(cfg)
    key = jax.random.PRNGKey(0)

    # Warmup: pay JIT compile cost.
    for _ in range(n_warmup):
        out = run_kernel(cfg, inputs, params, key)
        jax.block_until_ready(out.brand_sales)

    # Timed repeats.
    times = []
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        out = run_kernel(cfg, inputs, params, key)
        jax.block_until_ready(out.brand_sales)
        times.append(time.perf_counter() - t0)

    return {
        "T": T,
        "N": N,
        "B": cfg.n_brands,
        "R": cfg.n_regions,
        "K": cfg.n_channels,
        "min_ms": min(times) * 1000.0,
        "median_ms": sorted(times)[len(times) // 2] * 1000.0,
        "max_ms": max(times) * 1000.0,
    }


def bench_vmap_over_seeds(T: int, N: int, n_seeds: int = 100) -> dict[str, float]:
    cfg = _cfg(T, N)
    inputs, params = _inputs(cfg), _params(cfg)
    keys = jax.random.split(jax.random.PRNGKey(0), n_seeds)
    fn = jax.vmap(lambda k: run_kernel(cfg, inputs, params, k))

    # Warmup.
    jax.block_until_ready(fn(keys).brand_sales)

    t0 = time.perf_counter()
    out = fn(keys)
    jax.block_until_ready(out.brand_sales)
    elapsed_s = time.perf_counter() - t0
    return {
        "T": T,
        "N": N,
        "n_seeds": n_seeds,
        "total_s": elapsed_s,
        "per_seed_ms": elapsed_s * 1000.0 / n_seeds,
    }


def main() -> None:
    print("\n=== Single-call benchmark (after JIT warmup) ===")
    grid = [(52, 1_000), (52, 10_000), (26, 50_000), (12, 50_000)]
    single: list[dict[str, float]] = []
    for T, N in grid:
        row = bench_one(T, N)
        single.append(row)
        print(
            f"  T={row['T']:<3d} N={row['N']:<6d} B={row['B']} R={row['R']} K={row['K']:<2d}  "
            f"median {row['median_ms']:7.2f} ms   (min {row['min_ms']:7.2f} / max {row['max_ms']:7.2f})"
        )

    print("\n=== vmap over 100 seeds ===")
    vmap_rows: list[dict[str, float]] = []
    for T, N in grid[:3]:
        row = bench_vmap_over_seeds(T, N, n_seeds=100)
        vmap_rows.append(row)
        print(
            f"  T={row['T']:<3d} N={row['N']:<6d}  100 seeds in {row['total_s']:6.2f} s  "
            f"= {row['per_seed_ms']:6.2f} ms/seed"
        )

    out_path = REPO_ROOT / "docs" / "benchmarks.json"
    out_path.write_text(json.dumps({"single": single, "vmap": vmap_rows}, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
