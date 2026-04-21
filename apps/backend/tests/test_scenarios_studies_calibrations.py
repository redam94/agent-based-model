"""End-to-end tests for newly-real ``/scenarios``, ``/studies``, ``/calibrations``.

The worker bodies for studies + calibrations are scaffolding stubs (return
failed + clear error), but the HTTP endpoints are real: accept, validate,
persist to SQLite, enqueue on arq. These tests mock ``create_pool`` so
they don't need a live Redis.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

DATASET_FP = "a" * 64
CONFIG_FP = "b" * 64


@pytest.fixture
def seeded(client: TestClient, metadata_db_path: Path) -> None:
    """Seed dataset + config rows so calibration POST passes fk checks."""
    from abm_api.metadata import ConfigRecord, DatasetRecord, MetadataStore

    md = MetadataStore(path=metadata_db_path)
    md.upsert_dataset(
        DatasetRecord(
            dataset_id=DATASET_FP, fingerprint=DATASET_FP, name=None,
            created_at=datetime.now(UTC), frames=[],
        )
    )
    md.upsert_config(
        ConfigRecord(
            config_id=CONFIG_FP, fingerprint=CONFIG_FP, name=None,
            created_at=datetime.now(UTC), files=[],
        )
    )


# ---------------------------------------------------------------------------
# scenarios
# ---------------------------------------------------------------------------


def test_create_scenario_roundtrip(client: TestClient) -> None:
    body = {
        "scenario_id": "scn-a",
        "description": "demo",
        "spend_multipliers": {"tv": 1.2, "digital": 0.9},
        "acknowledged_extrapolation": False,
    }
    r = client.post("/scenarios", json=body)
    assert r.status_code == 201, r.text
    info = r.json()
    assert info["scenario_id"] == "scn-a"
    assert info["support_class"] == "unknown"

    r2 = client.get("/scenarios/scn-a")
    assert r2.status_code == 200
    assert r2.json()["spend_multipliers"]["tv"] == 1.2

    r3 = client.get("/scenarios")
    assert any(s["scenario_id"] == "scn-a" for s in r3.json())


def test_scenario_rejects_non_positive_multipliers(client: TestClient) -> None:
    body = {
        "scenario_id": "scn-bad",
        "spend_multipliers": {"tv": 0.0},
    }
    r = client.post("/scenarios", json=body)
    assert r.status_code == 422


def test_scenario_404(client: TestClient) -> None:
    r = client.get("/scenarios/nope")
    assert r.status_code == 404


# ---------------------------------------------------------------------------
# studies
# ---------------------------------------------------------------------------


def test_submit_study_accepts_and_enqueues(client: TestClient) -> None:
    body = {
        "study_id": "study-a",
        "kind": "sobol",
        "calibration_id": "cal-x",
        "dataset_id": DATASET_FP,
        "config_id": CONFIG_FP,
        "n_samples": 256,
    }
    with patch("abm_api.routers.studies.create_pool", new=AsyncMock()) as mp:
        pool = AsyncMock()
        mp.return_value = pool
        r = client.post("/studies", json=body)
    assert r.status_code == 202, r.text
    assert r.json()["study_id"] == "study-a"
    assert r.json()["status"] == "queued"
    pool.enqueue_job.assert_awaited_once()
    args, kwargs = pool.enqueue_job.call_args
    assert args[0] == "run_study_task"
    assert kwargs["_job_id"] == "study-a"


def test_kernel_kind_requires_dataset_id(client: TestClient) -> None:
    """sobol/morris/uq/power simulate the kernel; without dataset_id+config_id 422."""
    with patch("abm_api.routers.studies.create_pool", new=AsyncMock()):
        r = client.post("/studies", json={
            "study_id": "s-missing", "kind": "morris", "calibration_id": "c",
            "n_samples": 32,
        })
    assert r.status_code == 422
    assert "dataset_id" in r.json()["detail"]


def test_get_study_roundtrip(client: TestClient) -> None:
    body = {"study_id": "study-b", "kind": "lhs", "calibration_id": "cal-x", "n_samples": 128}
    with patch("abm_api.routers.studies.create_pool", new=AsyncMock()):
        client.post("/studies", json=body)
    r = client.get("/studies/study-b")
    assert r.status_code == 200
    assert r.json()["kind"] == "lhs"


def test_list_studies(client: TestClient) -> None:
    with patch("abm_api.routers.studies.create_pool", new=AsyncMock()):
        client.post("/studies", json={
            "study_id": "s-lhs", "kind": "lhs", "calibration_id": "c", "n_samples": 64,
        })
        client.post("/studies", json={
            "study_id": "s-ps", "kind": "prior_sensitivity", "calibration_id": "c",
            "n_samples": 64,
        })
    r = client.get("/studies")
    ids = {s["study_id"] for s in r.json()}
    assert {"s-lhs", "s-ps"} <= ids


def test_study_unknown_kind_rejected(client: TestClient) -> None:
    with patch("abm_api.routers.studies.create_pool", new=AsyncMock()):
        r = client.post("/studies", json={
            "study_id": "bad", "kind": "not-a-real-kind", "calibration_id": "c", "n_samples": 32,
        })
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# calibrations
# ---------------------------------------------------------------------------


def test_submit_calibration_missing_dataset(client: TestClient) -> None:
    body = {
        "calibration_id": "cal-1", "dataset_id": "0" * 64, "config_id": "0" * 64,
        "n_waves": 3,
    }
    with patch("abm_api.routers.calibrations.create_pool", new=AsyncMock()):
        r = client.post("/calibrations", json=body)
    assert r.status_code == 404
    assert "dataset" in r.json()["detail"]


def test_submit_calibration_happy_path(
    client: TestClient, seeded, metadata_db_path: Path,
) -> None:
    del seeded
    body = {
        "calibration_id": "cal-live",
        "dataset_id": DATASET_FP,
        "config_id": CONFIG_FP,
        "n_waves": 2,
    }
    with patch("abm_api.routers.calibrations.create_pool", new=AsyncMock()) as mp:
        pool = AsyncMock()
        mp.return_value = pool
        r = client.post("/calibrations", json=body)
    assert r.status_code == 202, r.text
    assert r.json()["status"] == "queued"
    pool.enqueue_job.assert_awaited_once()

    # Round-trip GET.
    r2 = client.get("/calibrations/cal-live")
    assert r2.status_code == 200
    assert r2.json()["n_waves"] == 2

    # List includes it.
    r3 = client.get("/calibrations")
    assert any(c["calibration_id"] == "cal-live" for c in r3.json())


def test_calibration_dedup_completed(
    client: TestClient, seeded, metadata_db_path: Path,
) -> None:
    del seeded
    from abm_api.metadata import CalibrationRecord, MetadataStore

    md = MetadataStore(path=metadata_db_path)
    md.upsert_calibration(
        CalibrationRecord(
            calibration_id="cal-done",
            dataset_id=DATASET_FP,
            config_id=CONFIG_FP,
            n_waves=3,
            status="completed",
            created_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            error=None,
            manifest_key="calibrations/cal-done/manifest.json",
        )
    )
    body = {
        "calibration_id": "cal-done", "dataset_id": DATASET_FP,
        "config_id": CONFIG_FP, "n_waves": 3,
    }
    with patch("abm_api.routers.calibrations.create_pool", new=AsyncMock()):
        r = client.post("/calibrations", json=body)
    assert r.status_code == 202
    assert r.json()["deduplicated"] is True


# ---------------------------------------------------------------------------
# worker stub tasks should mark failed with a clear message
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_calibration_task_marks_failed() -> None:
    from abm_worker.tasks.run_calibration_task import run_calibration_task

    out = await run_calibration_task({}, {"calibration_id": "c"})
    assert out["status"] == "failed"
    assert "scaffolding stub" in out["error"]
