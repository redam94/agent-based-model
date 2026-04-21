"""Generate a minimal dataset + config bundle the frontend can upload.

Produces two subdirectories under ``test_fixtures/demo/``:

* ``dataset/`` -- five parquet files (spend, price, agents,
  agent_channel_prefs, agent_brand_affinity). These match the required
  frames enforced by ``POST /datasets``.
* ``config/`` -- four YAMLs (brands, regions, channels, frequency_caps)
  that satisfy the pydantic ``load_configs`` bundle validator.

Intended flow:
1. Run this script (idempotent; overwrites in place).
2. On the frontend Datasets page, drag in all parquets from ``dataset/``;
   set name to e.g. ``demo``. Backend returns a ``dataset_id``.
3. On the Configs page, drag in all YAMLs from ``config/``. Backend
   returns a ``config_id``.
4. On the Runs page, submit a run with those two IDs + any seed. The
   kernel simulates and writes ``brand_sales.parquet`` etc.
5. Optionally submit a calibration (``POST /calibrations``) pointing at
   the same IDs; the worker body is stubbed pending P3 pipeline wiring.

Kept tiny on purpose (horizon=4 weeks, 2 brands, 1 region, 2 channels,
8 agents) so end-to-end round-trips in seconds and all uploads fit
comfortably in a browser drag-drop.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "test_fixtures" / "demo"
DATASET_DIR = OUT / "dataset"
CONFIG_DIR = OUT / "config"

BRANDS = ("acme", "zenith")
REGIONS = ("national",)
CHANNELS = ("tv", "digital")
SEGMENTS = ("urban", "suburban")
HORIZON = 4  # weeks
N_AGENTS = 8


def _mkdirs() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)


def _to_pyarrow_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Pandera schemas expect string-dtype columns, not object-dtype."""
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype("string[pyarrow]")
    return df


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    df = _to_pyarrow_strings(df)
    df.to_parquet(path, index=False)
    print(f"wrote {path.relative_to(REPO)}  ({path.stat().st_size:,} bytes, {len(df)} rows)")


def build_spend() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for t in range(HORIZON):
        for b in BRANDS:
            for r in REGIONS:
                for k in CHANNELS:
                    # Brand acme spends ~2x on TV; zenith ~1.5x on digital. Realistic contrast.
                    base = 100.0 if k == "tv" else 60.0
                    mult = 2.0 if (b == "acme" and k == "tv") else (
                        1.5 if (b == "zenith" and k == "digital") else 1.0
                    )
                    rows.append({
                        "period": t, "brand": b, "region": r, "channel": k,
                        "spend": float(base * mult * (1.0 + 0.1 * rng.standard_normal())),
                    })
    return pd.DataFrame(rows)


def build_price() -> pd.DataFrame:
    rows = []
    for t in range(HORIZON):
        for b in BRANDS:
            for r in REGIONS:
                price = 9.99 if b == "acme" else 7.49
                rows.append({"period": t, "brand": b, "region": r, "price": price})
    return pd.DataFrame(rows)


def build_agents() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame({
        "agent_id": np.arange(N_AGENTS, dtype=np.int64),
        "region": [REGIONS[0]] * N_AGENTS,
        "segment": [SEGMENTS[i % len(SEGMENTS)] for i in range(N_AGENTS)],
    })


def build_agent_channel_prefs() -> pd.DataFrame:
    rng = np.random.default_rng(2)
    rows = []
    for aid in range(N_AGENTS):
        for k in CHANNELS:
            rows.append({
                "agent_id": int(aid), "channel": k,
                "weight": float(np.clip(rng.uniform(0.3, 1.0), 0.0, None)),
            })
    return pd.DataFrame(rows)


def build_agent_brand_affinity() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    rows = []
    for aid in range(N_AGENTS):
        for b in BRANDS:
            rows.append({
                "agent_id": int(aid), "brand": b,
                "affinity": float(np.clip(rng.uniform(0.1, 0.8), 0.0, 1.0)),
            })
    return pd.DataFrame(rows)


def write_dataset() -> None:
    _write_parquet(build_spend(),                 DATASET_DIR / "spend.parquet")
    _write_parquet(build_price(),                 DATASET_DIR / "price.parquet")
    _write_parquet(build_agents(),                DATASET_DIR / "agents.parquet")
    _write_parquet(build_agent_channel_prefs(),   DATASET_DIR / "agent_channel_prefs.parquet")
    _write_parquet(build_agent_brand_affinity(),  DATASET_DIR / "agent_brand_affinity.parquet")


# ---------------------------------------------------------------------------
# Config bundle
# ---------------------------------------------------------------------------


def _write_yaml(path: Path, body: str) -> None:
    path.write_text(body)
    print(f"wrote {path.relative_to(REPO)}  ({path.stat().st_size:,} bytes)")


def write_config() -> None:
    _write_yaml(CONFIG_DIR / "brands.yaml", """\
names: [acme, zenith]
display_names:
  acme: Acme
  zenith: Zenith
focal_brands: [acme]
""")

    _write_yaml(CONFIG_DIR / "regions.yaml", """\
names: [national]
population:
  national: 100000
cost_of_living_index:
  national: 1.0
""")

    _write_yaml(CONFIG_DIR / "channels.yaml", """\
names: [tv, digital]
channels:
  tv:
    name: tv
    display_name: Linear TV
    cpm_reference: 20.0
    reach_curve_kind: log
    adstock_decay_prior_mean: 0.5
    adstock_decay_prior_sd: 0.15
    hill_shape_prior_mean: 1.5
    hill_shape_prior_sd: 0.5
    hill_half_sat_prior_mean: 1.0
    hill_half_sat_prior_sd: 0.3
  digital:
    name: digital
    display_name: Digital
    cpm_reference: 8.0
    reach_curve_kind: concave
    adstock_decay_prior_mean: 0.3
    adstock_decay_prior_sd: 0.1
    hill_shape_prior_mean: 1.2
    hill_shape_prior_sd: 0.4
    hill_half_sat_prior_mean: 0.7
    hill_half_sat_prior_sd: 0.25
""")

    _write_yaml(CONFIG_DIR / "frequency_caps.yaml", """\
caps:
  tv: 3
  digital: 6
""")


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------


README_BODY = """\
# demo fixtures

Small end-to-end bundle for exercising the frontend against a live backend.

Regenerate with:

    .venv/bin/python scripts/build_demo_fixtures.py

## Shape

* `dataset/` — 5 parquet files required by `POST /datasets`:
  - `spend.parquet` — per-(period, brand, region, channel), 4w x 2b x 1r x 2k = 16 rows
  - `price.parquet` — per-(period, brand, region), 8 rows
  - `agents.parquet` — 8 agents across 2 segments
  - `agent_channel_prefs.parquet` — 16 rows
  - `agent_brand_affinity.parquet` — 16 rows
* `config/` — 4 YAMLs required by `POST /configs`:
  - `brands.yaml` — 2 brands (acme, zenith)
  - `regions.yaml` — 1 region (national)
  - `channels.yaml` — 2 channels (tv, digital) with literature adstock/Hill priors
  - `frequency_caps.yaml` — per-channel caps

Kernel output shape: `T=4, B=2, R=1, K=2, N=8`.

## Upload flow

1. **Datasets page** (`/datasets`): drop all 5 parquets from `dataset/`;
   optional name e.g. `demo`. Backend computes a content-addressed
   `dataset_id`; detail view lists every frame with row counts.
2. **Configs page** (`/configs`): drop all 4 YAMLs from `config/`.
   Backend returns `config_id`.
3. **Runs page** (`/runs`): pick the dataset + config from the dropdowns,
   pick any seed (e.g. 0). The kernel simulates in under a second; the
   run detail page shows SSE progress + manifest + artifact keys.
4. **Calibrations page** (`/calibrations`): submit with the same dataset +
   config IDs. The endpoint persists + enqueues `run_calibration_task`;
   the current worker body is an honest stub (posterior pipeline lands in
   a future session), so the run will transition `queued → failed` with
   a message pointing at the deferred work. The HTTP surface + metadata
   persistence are real.

## Works without Redis?

The **upload endpoints don't need Redis**: both `POST /datasets` and
`POST /configs` validate, fingerprint, persist to the object store, and
return `201` without touching arq. You can round-trip the fixtures and
see the detail pages on a backend booted with just:

    PYTHONPATH="apps/backend:apps/worker:packages/abm/src:packages/contracts/src" \\
    .venv/bin/uvicorn abm_api.main:app --host 127.0.0.1 --port 8765

The **run / calibration / optimization / study submit endpoints enqueue
on arq → Redis**, so a run submitted against a backend without Redis
returns `500` at the enqueue step (metadata + FK validation already
passed). To exercise the full simulation path either:

* Start Redis + the arq worker alongside the backend (the production
  deployment), or
* Use the in-process path via `pytest apps/backend/tests/` which
  dependency-overrides the store and mocks the pool.

The bundled `pytest packages/abm/tests/` + the kernel adapter validate
these fixtures simulate end-to-end against the JAX kernel independent of
any API.

## Fingerprint stability

Both endpoints are content-addressed:

* Dataset fingerprint hashes the parquet column bytes.
* Config fingerprint hashes parsed YAML content (comments / whitespace
  changes don't affect the ID).

So two uploads of identical fixtures collapse to the same IDs — safe to
replay without duplicating storage.
"""


def write_readme() -> None:
    (OUT / "README.md").write_text(README_BODY)
    print(f"wrote {(OUT / 'README.md').relative_to(REPO)}")


def main() -> None:
    _mkdirs()
    write_dataset()
    write_config()
    write_readme()
    print(f"\ndone. fixtures under {OUT.relative_to(REPO)}/")


if __name__ == "__main__":
    main()
