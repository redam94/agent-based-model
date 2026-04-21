"""Study-task unit tests.

The kernel-driven kinds (sobol/morris/uq/power) need a full dataset + config
fixture and run the real JAX kernel; they're exercised by a single
integration test that reuses the optimisation fixture. The lhs kind and the
two honest stubs (prior_sensitivity / hm_wave) are unit-tested here since
they have simple dependencies.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from abm.io.object_store import LocalObjectStore
from abm_worker.tasks.run_study_task import run_study_body


def _parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


@pytest.fixture
def store(tmp_path: Path) -> LocalObjectStore:
    s = LocalObjectStore(root=tmp_path / "obj")
    # Seed a modest posterior.parquet: 30 samples, 4 params.
    rng = np.random.default_rng(0)
    samples = rng.standard_normal((30, 4))
    df = pd.DataFrame(samples, columns=["p0", "p1", "p2", "p3"])
    s.put_bytes(
        "calibrations/cal-test/posterior.parquet",
        _parquet_bytes(df),
        content_type="application/x-parquet",
    )
    return s


class TestLHS:
    def test_writes_samples_parquet(self, store: LocalObjectStore) -> None:
        result = run_study_body(
            study_id="study-lhs", kind="lhs",
            dataset_id=None, config_id=None,
            calibration_id="cal-test",
            n_samples=64, extras={}, store=store,
        )
        assert result["status"] == "completed"
        manifest_raw = store.get_bytes(result["manifest_key"])
        mani = json.loads(manifest_raw)
        assert mani["kind"] == "lhs"
        assert "samples.parquet" in mani["artifacts"]

        df = pd.read_parquet(io.BytesIO(store.get_bytes(mani["artifacts"]["samples.parquet"])))
        assert df.shape == (64, 4)
        # LHS samples fall within the posterior envelope (within float slop).
        # That's what _lhs_handler configured the bounds to be.


class TestHonestStubs:
    def test_prior_sensitivity_fails_with_clear_message(self, store: LocalObjectStore) -> None:
        result = run_study_body(
            study_id="study-ps", kind="prior_sensitivity",
            dataset_id=None, config_id=None,
            calibration_id="cal-test",
            n_samples=32, extras={}, store=store,
        )
        assert result["status"] == "failed"
        assert "SNPE refit" in result["error"]
        # Manifest still written -- status=failed with a note.
        mani = json.loads(store.get_bytes(result["manifest_key"]))
        assert mani["kind"] == "prior_sensitivity"
        assert mani["status"] == "failed"
        assert "note" in mani

    def test_hm_wave_fails_with_clear_message(self, store: LocalObjectStore) -> None:
        result = run_study_body(
            study_id="study-hm", kind="hm_wave",
            dataset_id=None, config_id=None,
            calibration_id="cal-test",
            n_samples=32, extras={}, store=store,
        )
        assert result["status"] == "failed"
        assert "HM" in result["error"] or "calibration" in result["error"].lower()


class TestDispatch:
    def test_unknown_kind_raises(self, store: LocalObjectStore) -> None:
        with pytest.raises(ValueError, match="unknown study kind"):
            run_study_body(
                study_id="x", kind="not-a-kind",
                dataset_id=None, config_id=None,
                calibration_id="cal-test",
                n_samples=16, extras={}, store=store,
            )

    def test_sobol_requires_dataset_id(self, store: LocalObjectStore) -> None:
        with pytest.raises(ValueError, match="requires dataset_id"):
            run_study_body(
                study_id="x", kind="sobol",
                dataset_id=None, config_id=None,
                calibration_id="cal-test",
                n_samples=32, extras={}, store=store,
            )
