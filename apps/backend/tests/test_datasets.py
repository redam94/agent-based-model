"""End-to-end tests for /datasets via TestClient + LocalObjectStore."""

from __future__ import annotations

import io

import pandas as pd
from fastapi.testclient import TestClient


def _parquet(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def _valid_payload() -> list[tuple[str, tuple[str, bytes, str]]]:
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
        {"agent_id": [0, 1], "region": ["national"] * 2, "segment": ["x", "y"]}
    )
    prefs = pd.DataFrame(
        {"agent_id": [0, 1], "channel": ["tv", "tv"], "weight": [1.0, 1.0]}
    )
    aff = pd.DataFrame(
        {
            "agent_id": [0, 0, 1, 1],
            "brand": ["a", "b", "a", "b"],
            "affinity": [0.5, 0.5, 0.6, 0.4],
        }
    )
    return [
        ("files", ("spend.parquet", _parquet(spend), "application/x-parquet")),
        ("files", ("price.parquet", _parquet(price), "application/x-parquet")),
        ("files", ("agents.parquet", _parquet(agents), "application/x-parquet")),
        ("files", ("agent_channel_prefs.parquet", _parquet(prefs), "application/x-parquet")),
        ("files", ("agent_brand_affinity.parquet", _parquet(aff), "application/x-parquet")),
    ]


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_upload_dataset_roundtrip(client: TestClient) -> None:
    r = client.post("/datasets", files=_valid_payload())
    assert r.status_code == 201, r.text
    body = r.json()
    assert set(f["kind"] for f in body["frames"]) == {
        "spend",
        "price",
        "agents",
        "agent_channel_prefs",
        "agent_brand_affinity",
    }
    ds_id = body["dataset_id"]

    # GET single
    r2 = client.get(f"/datasets/{ds_id}")
    assert r2.status_code == 200
    assert r2.json()["dataset_id"] == ds_id

    # LIST
    r3 = client.get("/datasets")
    assert r3.status_code == 200
    ids = [d["dataset_id"] for d in r3.json()]
    assert ds_id in ids


def test_same_content_same_fingerprint(client: TestClient) -> None:
    """Two uploads of identical data produce the same dataset_id."""
    payload = _valid_payload()
    id_a = client.post("/datasets", files=payload).json()["dataset_id"]
    id_b = client.post("/datasets", files=_valid_payload()).json()["dataset_id"]
    assert id_a == id_b


def test_missing_required_frame_rejected(client: TestClient) -> None:
    payload = [p for p in _valid_payload() if not p[1][0].startswith("price")]
    r = client.post("/datasets", files=payload)
    assert r.status_code == 422
    assert "price" in r.text


def test_invalid_parquet_rejected(client: TestClient) -> None:
    bad = b"\x00\x01\x02\x03not parquet"
    payload = [("files", ("spend.parquet", bad, "application/x-parquet"))]
    r = client.post("/datasets", files=payload)
    assert r.status_code == 422


def test_negative_spend_rejected(client: TestClient) -> None:
    spend = pd.DataFrame(
        {
            "period": [0],
            "brand": ["a"],
            "region": ["national"],
            "channel": ["tv"],
            "spend": [-10.0],
        }
    )
    rest = [p for p in _valid_payload() if not p[1][0].startswith("spend")]
    payload: list[tuple[str, tuple[str, bytes, str]]] = [
        ("files", ("spend.parquet", _parquet(spend), "application/x-parquet")),
        *rest,
    ]
    r = client.post("/datasets", files=payload)
    assert r.status_code == 422


def test_unknown_frame_kind_rejected(client: TestClient) -> None:
    payload = [
        *_valid_payload(),
        ("files", ("mystery.parquet", _parquet(pd.DataFrame({"x": [1]})), "application/x-parquet")),
    ]
    r = client.post("/datasets", files=payload)
    assert r.status_code == 422


def test_get_unknown_dataset_404(client: TestClient) -> None:
    r = client.get("/datasets/" + "a" * 64)
    assert r.status_code == 404
