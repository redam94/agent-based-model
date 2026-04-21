"""End-to-end tests for ``/optimizations`` and artifact-fetch endpoints.

The worker side (arq task body) runs the full kernel + optimization loop;
these tests exercise the HTTP surface and mock out the redis enqueue. We
test:

* POST rejects when referenced dataset / config / posterior are missing.
* POST accepts a valid request and persists a queued record.
* GET by id round-trips.
* The artifact-fetch endpoints on ``/runs`` correctly stream bytes from
  the object store and 404 on unknown artifacts.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient


DATASET_FP = "a" * 64
CONFIG_FP = "b" * 64
RUN_FP = "c" * 64


@pytest.fixture
def seeded_stores(client: TestClient, object_store, metadata_db_path: Path) -> dict[str, str]:
    """Pre-populate metadata + a posterior.parquet so the optimization POST has
    something to point at. Returns the ids the tests reference."""
    from abm_api.metadata import ConfigRecord, DatasetRecord, MetadataStore
    from datetime import UTC, datetime

    md = MetadataStore(path=metadata_db_path)
    ds_id = DATASET_FP
    cfg_id = CONFIG_FP
    md.upsert_dataset(
        DatasetRecord(
            dataset_id=ds_id,
            fingerprint=ds_id,
            name="test-ds",
            created_at=datetime.now(UTC),
            frames=[],
        )
    )
    md.upsert_config(
        ConfigRecord(
            config_id=cfg_id,
            fingerprint=cfg_id,
            name="test-cfg",
            created_at=datetime.now(UTC),
            files=[],
        )
    )

    # Minimal posterior.parquet -- dim irrelevant for HTTP-level tests.
    df = pd.DataFrame({"theta0": [0.0, 0.1], "theta1": [0.1, 0.2]})
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    object_store.put_bytes(
        "calibrations/cal-x/posterior.parquet", buf.getvalue(),
        content_type="application/x-parquet",
    )

    return {"dataset_id": ds_id, "config_id": cfg_id, "calibration_id": "cal-x"}


def _submit_body(seeded: dict[str, str], **overrides) -> dict[str, object]:
    base = {
        "optimization_id": "opt-smoke",
        "dataset_id": seeded["dataset_id"],
        "config_id": seeded["config_id"],
        "calibration_id": seeded["calibration_id"],
        "mode": "best_mean",
        "kpi": "total_sales",
        "n_alloc": 2,
        "total_budget": 100.0,
        "n_posterior_samples": 8,
        "max_iter": 5,
    }
    base.update(overrides)
    return base


def test_post_optimization_missing_dataset(client: TestClient, seeded_stores: dict[str, str]) -> None:
    body = _submit_body(seeded_stores, dataset_id="c" * 64)
    with patch("abm_api.routers.optimizations.create_pool", new=AsyncMock()):
        r = client.post("/optimizations", json=body)
    assert r.status_code == 404
    assert "dataset" in r.json()["detail"]


def test_post_optimization_missing_posterior(client: TestClient, seeded_stores: dict[str, str]) -> None:
    body = _submit_body(seeded_stores, calibration_id="not-there")
    with patch("abm_api.routers.optimizations.create_pool", new=AsyncMock()):
        r = client.post("/optimizations", json=body)
    assert r.status_code == 404
    assert "posterior" in r.json()["detail"].lower()


def test_post_optimization_accepts_and_persists(
    client: TestClient, seeded_stores: dict[str, str]
) -> None:
    body = _submit_body(seeded_stores)
    with patch("abm_api.routers.optimizations.create_pool", new=AsyncMock()) as mock_pool:
        # create_pool returns a pool; enqueue_job is an AsyncMock method on it.
        pool = AsyncMock()
        mock_pool.return_value = pool
        r = client.post("/optimizations", json=body)
    assert r.status_code == 202, r.text
    payload = r.json()
    assert payload["optimization_id"] == "opt-smoke"
    assert payload["status"] == "queued"
    assert payload["deduplicated"] is False
    pool.enqueue_job.assert_awaited_once()
    args, kwargs = pool.enqueue_job.call_args
    assert args[0] == "run_optimization_task"
    assert kwargs["_job_id"] == "opt-smoke"

    # Round-trip GET.
    r2 = client.get("/optimizations/opt-smoke")
    assert r2.status_code == 200
    info = r2.json()
    assert info["status"] == "queued"
    assert info["mode"] == "best_mean"
    assert info["kpi"] == "total_sales"


def test_post_optimization_dedup_completed(
    client: TestClient, seeded_stores: dict[str, str], metadata_db_path: Path
) -> None:
    from abm_api.metadata import MetadataStore, OptimizationRecord
    from datetime import UTC, datetime

    md = MetadataStore(path=metadata_db_path)
    md.upsert_optimization(
        OptimizationRecord(
            optimization_id="opt-dup",
            dataset_id=seeded_stores["dataset_id"],
            config_id=seeded_stores["config_id"],
            calibration_id=seeded_stores["calibration_id"],
            mode="best_mean",
            kpi="total_sales",
            n_alloc=2,
            total_budget=100.0,
            status="completed",
            created_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            error=None,
            manifest_key="optimizations/opt-dup/manifest.json",
            allocation_key=None,
            worst_case_bound_key=None,
        )
    )
    body = _submit_body(seeded_stores, optimization_id="opt-dup")
    with patch("abm_api.routers.optimizations.create_pool", new=AsyncMock()):
        r = client.post("/optimizations", json=body)
    assert r.status_code == 202
    assert r.json()["deduplicated"] is True
    assert r.json()["status"] == "completed"


def test_post_optimization_rejects_n_alloc_mismatch(
    client: TestClient, seeded_stores: dict[str, str], object_store, metadata_db_path: Path,
) -> None:
    """When channels.yaml declares K=1 but submit says n_alloc=2, reject with 422."""
    from abm_api.metadata import ConfigRecord, MetadataStore
    from datetime import UTC, datetime

    md = MetadataStore(path=metadata_db_path)
    cfg_id = "d" * 64
    object_store.put_bytes(
        f"configs/{cfg_id}/channels.yaml",
        b"names: [tv]\n",
        content_type="application/yaml",
    )
    md.upsert_config(
        ConfigRecord(
            config_id=cfg_id,
            fingerprint=cfg_id,
            name=None,
            created_at=datetime.now(UTC),
            files=[{"filename": "channels.yaml", "object_key": f"configs/{cfg_id}/channels.yaml",
                    "size_bytes": 16}],
        )
    )
    body = _submit_body(seeded_stores, config_id=cfg_id, n_alloc=2)
    with patch("abm_api.routers.optimizations.create_pool", new=AsyncMock()):
        r = client.post("/optimizations", json=body)
    assert r.status_code == 422
    assert "n_alloc" in r.json()["detail"]
    assert "n_channels (1)" in r.json()["detail"]


def test_list_optimizations(client: TestClient, seeded_stores: dict[str, str]) -> None:
    body = _submit_body(seeded_stores, optimization_id="opt-a")
    with patch("abm_api.routers.optimizations.create_pool", new=AsyncMock()):
        client.post("/optimizations", json=body)
    r = client.get("/optimizations")
    assert r.status_code == 200
    items = r.json()
    assert any(i["optimization_id"] == "opt-a" for i in items)


# ---------------------------------------------------------------------------
# Artifact-fetch endpoints (T6.11 backend half)
# ---------------------------------------------------------------------------


def _seed_run_with_manifest(object_store, metadata_db_path: Path, run_id: str) -> None:
    """Write a manifest + artifact bytes; upsert run metadata."""
    from abm_api.metadata import MetadataStore, RunRecord
    from datetime import UTC, datetime

    md = MetadataStore(path=metadata_db_path)
    manifest = {
        "run_id": run_id,
        "dataset_id": DATASET_FP,
        "config_id": CONFIG_FP,
        "seed": 0,
        "scenario_id": None,
        "code_version": "v0",
        "dataset_fingerprint": DATASET_FP,
        "config_fingerprint": CONFIG_FP,
        "kernel_variant": "default",
        "artifacts": {
            "brand_sales": f"runs/{run_id}/brand_sales.parquet",
            "manifest": f"runs/{run_id}/manifest.json",
        },
    }
    object_store.put_bytes(
        f"runs/{run_id}/manifest.json",
        json.dumps(manifest).encode("utf-8"),
        content_type="application/json",
    )
    object_store.put_bytes(
        f"runs/{run_id}/brand_sales.parquet",
        b"\x89PAR1fake-parquet-bytes\x00\x00",
        content_type="application/x-parquet",
    )
    md.upsert_dataset(
        __import__("abm_api.metadata", fromlist=["DatasetRecord"]).DatasetRecord(
            dataset_id=DATASET_FP,
            fingerprint=DATASET_FP,
            name=None,
            created_at=datetime.now(UTC),
            frames=[],
        )
    )
    md.upsert_config(
        __import__("abm_api.metadata", fromlist=["ConfigRecord"]).ConfigRecord(
            config_id=CONFIG_FP,
            fingerprint=CONFIG_FP,
            name=None,
            created_at=datetime.now(UTC),
            files=[],
        )
    )
    md.upsert_run(
        run_id=run_id,
        dataset_id=DATASET_FP,
        config_id=CONFIG_FP,
        scenario_id=None,
        seed=0,
        status="completed",
    )


def test_list_artifacts(client: TestClient, object_store, metadata_db_path: Path) -> None:
    run_id = RUN_FP
    _seed_run_with_manifest(object_store, metadata_db_path, run_id)
    r = client.get(f"/runs/{run_id}/artifacts")
    assert r.status_code == 200
    m = r.json()
    assert "brand_sales" in m
    assert m["brand_sales"].endswith("brand_sales.parquet")


def test_get_artifact_streams_bytes(
    client: TestClient, object_store, metadata_db_path: Path,
) -> None:
    run_id = RUN_FP
    _seed_run_with_manifest(object_store, metadata_db_path, run_id)
    r = client.get(f"/runs/{run_id}/artifacts/brand_sales")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/x-parquet"
    assert r.content.startswith(b"\x89PAR1")


def test_get_artifact_unknown_name_404(
    client: TestClient, object_store, metadata_db_path: Path,
) -> None:
    run_id = RUN_FP
    _seed_run_with_manifest(object_store, metadata_db_path, run_id)
    r = client.get(f"/runs/{run_id}/artifacts/unknown_kind")
    assert r.status_code == 404
    assert "unknown_kind" in r.json()["detail"]


def test_optimization_artifact_streams_bytes(
    client: TestClient, seeded_stores: dict[str, str], object_store, metadata_db_path: Path,
) -> None:
    from datetime import UTC, datetime

    from abm_api.metadata import MetadataStore, OptimizationRecord

    md = MetadataStore(path=metadata_db_path)
    md.upsert_optimization(
        OptimizationRecord(
            optimization_id="opt-art", dataset_id=seeded_stores["dataset_id"],
            config_id=seeded_stores["config_id"], calibration_id=seeded_stores["calibration_id"],
            mode="best_mean", kpi="total_sales", n_alloc=2, total_budget=100.0,
            status="completed",
            created_at=datetime.now(UTC), completed_at=datetime.now(UTC),
            error=None, manifest_key="optimizations/opt-art/manifest.json",
            allocation_key="optimizations/opt-art/allocation.parquet",
            worst_case_bound_key=None,
        )
    )
    object_store.put_bytes(
        "optimizations/opt-art/allocation.parquet", b"\x89PAR1toy\x00",
        content_type="application/x-parquet",
    )

    r = client.get("/optimizations/opt-art/artifacts/allocation.parquet")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/x-parquet"
    assert r.content.startswith(b"\x89PAR1")

    r2 = client.get("/optimizations/opt-art/artifacts/unknown.parquet")
    assert r2.status_code == 404

    r3 = client.get("/optimizations/nope/artifacts/allocation.parquet")
    assert r3.status_code == 404


def test_get_artifact_no_manifest_404(client: TestClient, metadata_db_path: Path) -> None:
    from abm_api.metadata import MetadataStore

    run_id = "f" * 64
    md = MetadataStore(path=metadata_db_path)
    md.upsert_run(
        run_id=run_id,
        dataset_id=DATASET_FP,
        config_id=CONFIG_FP,
        scenario_id=None,
        seed=0,
        status="queued",
    )
    r = client.get(f"/runs/{run_id}/artifacts")
    assert r.status_code == 404
