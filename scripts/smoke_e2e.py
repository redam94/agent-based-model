"""Full-stack smoke test: upload dataset + config, submit run, poll to completion.

Run against a live dev compose::

    docker compose -f infra/compose/docker-compose.dev.yml up -d --build
    .venv/bin/python scripts/smoke_e2e.py
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import httpx
import pandas as pd


API = "http://localhost:8000"


def _parquet(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def _dataset_payload() -> dict[str, list[tuple[str, tuple[str, bytes, str]]]]:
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
        {"agent_id": [0, 1, 2], "region": ["national"] * 3, "segment": ["x", "y", "x"]}
    )
    prefs = pd.DataFrame(
        {"agent_id": [0, 1, 2], "channel": ["tv"] * 3, "weight": [1.0, 1.0, 1.0]}
    )
    aff = pd.DataFrame(
        {
            "agent_id": [0, 0, 1, 1, 2, 2],
            "brand": ["a", "b"] * 3,
            "affinity": [0.5, 0.5, 0.6, 0.4, 0.3, 0.7],
        }
    )
    return {
        "files": [
            ("files", ("spend.parquet", _parquet(spend), "application/x-parquet")),
            ("files", ("price.parquet", _parquet(price), "application/x-parquet")),
            ("files", ("agents.parquet", _parquet(agents), "application/x-parquet")),
            ("files", ("agent_channel_prefs.parquet", _parquet(prefs), "application/x-parquet")),
            ("files", ("agent_brand_affinity.parquet", _parquet(aff), "application/x-parquet")),
        ]
    }


_CHANNELS_YAML = """\
names: [tv]
channels:
  tv:
    name: tv
    cpm_reference: 20.0
    adstock_decay_prior_mean: 0.5
    adstock_decay_prior_sd: 0.15
    hill_shape_prior_mean: 1.5
    hill_shape_prior_sd: 0.5
    hill_half_sat_prior_mean: 1.0
    hill_half_sat_prior_sd: 0.3
"""


def _config_payload() -> dict[str, list[tuple[str, tuple[str, bytes, str]]]]:
    return {
        "files": [
            ("files", ("brands.yaml", b"names: [a, b]\n", "application/yaml")),
            ("files", ("regions.yaml", b"names: [national]\n", "application/yaml")),
            ("files", ("channels.yaml", _CHANNELS_YAML.encode("utf-8"), "application/yaml")),
            ("files", ("frequency_caps.yaml", b"caps:\n  tv: 3\n", "application/yaml")),
        ]
    }


def main() -> int:
    with httpx.Client(base_url=API, timeout=60.0) as c:
        r = c.get("/health")
        r.raise_for_status()
        print("health:", r.json())

        # Upload dataset.
        ds = c.post("/datasets", files=_dataset_payload()["files"]).json()
        print("dataset_id:", ds["dataset_id"])

        # Upload config bundle.
        cfg = c.post("/configs", files=_config_payload()["files"]).json()
        print("config_id:", cfg["config_id"])

        # Submit a run.
        submit = c.post(
            "/runs",
            json={"dataset_id": ds["dataset_id"], "config_id": cfg["config_id"], "seed": 0},
        )
        submit.raise_for_status()
        run = submit.json()
        run_id = run["run_id"]
        print("submit:", json.dumps(run, indent=2))

        # Poll for completion.
        for _ in range(60):
            info = c.get(f"/runs/{run_id}").json()
            status = info["status"]
            if status in ("completed", "failed", "cancelled"):
                print(f"run finished: {status}")
                print(json.dumps(info, indent=2, default=str))
                return 0 if status == "completed" else 1
            print(f"  ... status={status}")
            time.sleep(2)
        print("TIMED OUT waiting for run to finish")
        return 2


if __name__ == "__main__":
    sys.exit(main())
