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

    PYTHONPATH="apps/backend:apps/worker:packages/abm/src:packages/contracts/src" \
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
