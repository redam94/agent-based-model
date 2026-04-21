"""Integration test: run_simulation end-to-end against LocalObjectStore."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from abm.io.object_store import LocalObjectStore
from abm.kernel.progress import (
    EventCancelFlag,
    tracking_progress_hook,
)

# The worker package lives under apps/worker; add to sys.path so pytest
# resolves it without a full install.
_WORKER_SRC = Path(__file__).resolve().parents[4] / "apps" / "worker"
if str(_WORKER_SRC) not in sys.path:
    sys.path.insert(0, str(_WORKER_SRC))

from abm_worker.tasks.run_simulation import (  # noqa: E402
    SimulationRequest,
    run_simulation,
)

# ---------------------------------------------------------------------------
# Dataset + config fixtures
# ---------------------------------------------------------------------------


def _seed_dataset(store: LocalObjectStore, dataset_id: str) -> None:
    prefix = f"datasets/{dataset_id}/"

    spend = pd.DataFrame(
        {
            "period": [0, 0, 1, 1],
            "brand": ["a", "b", "a", "b"],
            "region": ["national"] * 4,
            "channel": ["tv"] * 4,
            "spend": [100.0, 50.0, 120.0, 40.0],
        }
    )
    price = pd.DataFrame(
        {
            "period": [0, 0, 1, 1],
            "brand": ["a", "b", "a", "b"],
            "region": ["national"] * 4,
            "price": [9.99, 7.49, 9.99, 7.49],
        }
    )
    agents = pd.DataFrame(
        {
            "agent_id": [0, 1, 2],
            "region": ["national"] * 3,
            "segment": ["x", "y", "x"],
        }
    )
    channel_prefs = pd.DataFrame(
        {
            "agent_id": [0, 1, 2],
            "channel": ["tv", "tv", "tv"],
            "weight": [1.0, 1.0, 1.0],
        }
    )
    affinity = pd.DataFrame(
        {
            "agent_id": [0, 0, 1, 1, 2, 2],
            "brand": ["a", "b"] * 3,
            "affinity": [0.5, 0.5, 0.6, 0.4, 0.3, 0.7],
        }
    )

    for name, df in (
        ("spend", spend),
        ("price", price),
        ("agents", agents),
        ("agent_channel_prefs", channel_prefs),
        ("agent_brand_affinity", affinity),
    ):
        buf_path = Path(f"{prefix}{name}.parquet").name
        tmp = Path("/tmp") / f"_{buf_path}"
        df.to_parquet(tmp)
        store.put_file(f"{prefix}{name}.parquet", tmp)
        tmp.unlink()


def _seed_config(store: LocalObjectStore, config_id: str) -> None:
    prefix = f"configs/{config_id}/"
    files: dict[str, str] = {
        "brands.yaml": "names: [a, b]\n",
        "regions.yaml": "names: [national]\n",
        "channels.yaml": (
            "names: [tv]\n"
            "channels:\n"
            "  tv:\n"
            "    name: tv\n"
            "    cpm_reference: 20.0\n"
            "    adstock_decay_prior_mean: 0.5\n"
            "    adstock_decay_prior_sd: 0.15\n"
            "    hill_shape_prior_mean: 1.5\n"
            "    hill_shape_prior_sd: 0.5\n"
            "    hill_half_sat_prior_mean: 1.0\n"
            "    hill_half_sat_prior_sd: 0.3\n"
        ),
        "frequency_caps.yaml": "caps:\n  tv: 3\n",
    }
    for name, text in files.items():
        store.put_bytes(f"{prefix}{name}", text.encode("utf-8"))


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_run_simulation_end_to_end(tmp_path: Path) -> None:
    store = LocalObjectStore(root=tmp_path)
    _seed_dataset(store, "ds1")
    _seed_config(store, "cfg1")

    req = SimulationRequest(
        run_id="run1",
        dataset_id="ds1",
        config_id="cfg1",
        seed=0,
        dataset_fingerprint="df" * 32,
        config_fingerprint="cf" * 32,
        code_version="deadbeef",
    )
    hook, events = tracking_progress_hook()
    result = run_simulation(request=req, store=store, hook=hook)

    assert result.run_id == "run1"
    assert set(result.artifacts) == {"brand_sales", "share", "awareness"}
    for key in result.artifacts.values():
        assert store.exists(key)

    manifest_bytes = store.get_bytes(result.manifest_key)
    manifest = json.loads(manifest_bytes)
    assert manifest["run_id"] == "run1"
    assert manifest["code_version"] == "deadbeef"
    assert set(manifest["artifacts"]) == {"brand_sales", "share", "awareness"}

    # Progress emitted for each phase
    assert [e.phase for e in events] == [
        "load_dataset",
        "load_config",
        "build_inputs",
        "sample_params",
        "run_kernel",
        "complete",
    ]


def test_run_simulation_honours_cancel_flag(tmp_path: Path) -> None:
    store = LocalObjectStore(root=tmp_path)
    _seed_dataset(store, "ds1")
    _seed_config(store, "cfg1")

    cancel = EventCancelFlag()
    cancel.cancel()

    req = SimulationRequest(
        run_id="runC",
        dataset_id="ds1",
        config_id="cfg1",
        seed=0,
        dataset_fingerprint="df" * 32,
        config_fingerprint="cf" * 32,
        code_version="abc",
    )
    # Cancel is set before the first check, so the run should not produce artifacts.
    from abm.kernel.progress import Cancelled
    with pytest.raises(Cancelled):
        run_simulation(request=req, store=store, cancel=cancel)
    assert not store.exists("runs/runC/manifest.json")


def test_run_simulation_produces_per_period_sales_rows(tmp_path: Path) -> None:
    store = LocalObjectStore(root=tmp_path)
    _seed_dataset(store, "ds1")
    _seed_config(store, "cfg1")

    req = SimulationRequest(
        run_id="run2",
        dataset_id="ds1",
        config_id="cfg1",
        seed=42,
        dataset_fingerprint="d" * 64,
        config_fingerprint="c" * 64,
        code_version="abc",
    )
    run_simulation(request=req, store=store)

    # Pull the sales artifact back and verify schema.
    sales_bytes = store.get_bytes("runs/run2/brand_sales.parquet")
    import io

    sales_df = pd.read_parquet(io.BytesIO(sales_bytes))
    assert set(sales_df.columns) == {"period", "brand", "region", "value"}
    # T=2 periods x B=2 brands x R=1 region = 4 rows
    assert len(sales_df) == 4
    assert set(sales_df["brand"].unique()) == {"a", "b"}


def test_same_seed_produces_same_outputs(tmp_path: Path) -> None:
    """Deterministic: two runs with identical inputs (except run_id) are identical."""
    store = LocalObjectStore(root=tmp_path)
    _seed_dataset(store, "ds1")
    _seed_config(store, "cfg1")

    req_a = SimulationRequest(
        run_id="a",
        dataset_id="ds1",
        config_id="cfg1",
        seed=7,
        dataset_fingerprint="d" * 64,
        config_fingerprint="c" * 64,
        code_version="v",
    )
    req_b = SimulationRequest(
        run_id="b",
        dataset_id="ds1",
        config_id="cfg1",
        seed=7,
        dataset_fingerprint="d" * 64,
        config_fingerprint="c" * 64,
        code_version="v",
    )
    run_simulation(request=req_a, store=store)
    run_simulation(request=req_b, store=store)

    import io

    sa = pd.read_parquet(io.BytesIO(store.get_bytes("runs/a/brand_sales.parquet")))
    sb = pd.read_parquet(io.BytesIO(store.get_bytes("runs/b/brand_sales.parquet")))
    pd.testing.assert_frame_equal(sa, sb)
