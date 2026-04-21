"""Contract schemas: round-trip, id validation, strict extras."""

from __future__ import annotations

from datetime import datetime

import pytest
from abm_contracts import (
    ConfigInfo,
    DatasetInfo,
    ProgressEvent,
    RunInfo,
    RunManifest,
    RunSubmit,
    StoredFrame,
    StoredYamlFile,
)
from pydantic import ValidationError

_HEX64 = "a" * 64


def test_run_submit_validates_sha256_id() -> None:
    r = RunSubmit(dataset_id=_HEX64, config_id=_HEX64, seed=0)
    assert r.seed == 0
    assert r.scenario_id is None


def test_run_submit_rejects_non_hex_id() -> None:
    with pytest.raises(ValidationError):
        RunSubmit(dataset_id="not-a-hex", config_id=_HEX64, seed=0)


def test_run_submit_rejects_negative_seed() -> None:
    with pytest.raises(ValidationError):
        RunSubmit(dataset_id=_HEX64, config_id=_HEX64, seed=-1)


def test_dataset_info_roundtrip() -> None:
    info = DatasetInfo(
        dataset_id=_HEX64,
        fingerprint=_HEX64,
        name="demo",
        created_at=datetime(2026, 4, 20, 12, 0, 0),
        frames=[
            StoredFrame(kind="spend", object_key="datasets/x/spend.parquet", size_bytes=1, n_rows=4),
        ],
    )
    dumped = info.model_dump()
    assert DatasetInfo.model_validate(dumped) == info


def test_config_info_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ConfigInfo.model_validate(
            {
                "config_id": _HEX64,
                "fingerprint": _HEX64,
                "created_at": "2026-04-20T00:00:00",
                "files": [],
                "unexpected": 42,
            }
        )


def test_stored_yaml_file_rejects_bad_extension() -> None:
    with pytest.raises(ValidationError):
        StoredYamlFile(filename="brands.json", object_key="configs/x/brands.json", size_bytes=1)


def test_run_manifest_allows_artifact_dict() -> None:
    m = RunManifest(
        run_id=_HEX64,
        dataset_id=_HEX64,
        config_id=_HEX64,
        seed=0,
        code_version="abc123",
        artifacts={"brand_sales": "runs/.../brand_sales.parquet"},
        dataset_fingerprint=_HEX64,
        config_fingerprint=_HEX64,
    )
    assert "brand_sales" in m.artifacts


def test_run_info_with_scenario_and_manifest() -> None:
    m = RunManifest(
        run_id=_HEX64,
        dataset_id=_HEX64,
        config_id=_HEX64,
        scenario_id="cut_tv_20",
        seed=1,
        code_version="abc",
        dataset_fingerprint=_HEX64,
        config_fingerprint=_HEX64,
    )
    info = RunInfo(
        run_id=_HEX64,
        dataset_id=_HEX64,
        config_id=_HEX64,
        scenario_id="cut_tv_20",
        seed=1,
        status="completed",
        created_at=datetime.now(),
        manifest=m,
    )
    assert info.status == "completed"


def test_progress_event_schema() -> None:
    ev = ProgressEvent(run_id=_HEX64, phase="simulate", iteration=5, total=52)
    assert ev.model_dump()["phase"] == "simulate"


def test_scenario_id_validates_slug() -> None:
    ok = RunSubmit(dataset_id=_HEX64, config_id=_HEX64, seed=0, scenario_id="cut_tv_20")
    assert ok.scenario_id == "cut_tv_20"
    # slashes not allowed
    with pytest.raises(ValidationError):
        RunSubmit(dataset_id=_HEX64, config_id=_HEX64, seed=0, scenario_id="cut/tv")
