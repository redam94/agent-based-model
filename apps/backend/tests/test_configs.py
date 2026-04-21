"""End-to-end tests for /configs."""

from __future__ import annotations

from fastapi.testclient import TestClient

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


def _valid_yaml_payload() -> list[tuple[str, tuple[str, bytes, str]]]:
    return [
        ("files", ("brands.yaml", b"names: [a, b]\n", "application/yaml")),
        ("files", ("regions.yaml", b"names: [national]\n", "application/yaml")),
        ("files", ("channels.yaml", _CHANNELS_YAML.encode("utf-8"), "application/yaml")),
        ("files", ("frequency_caps.yaml", b"caps:\n  tv: 3\n", "application/yaml")),
    ]


def test_upload_config_bundle_roundtrip(client: TestClient) -> None:
    r = client.post("/configs", files=_valid_yaml_payload())
    assert r.status_code == 201, r.text
    body = r.json()
    cfg_id = body["config_id"]
    assert len(body["files"]) == 4

    r2 = client.get(f"/configs/{cfg_id}")
    assert r2.status_code == 200

    r3 = client.get("/configs")
    assert cfg_id in {c["config_id"] for c in r3.json()}


def test_missing_required_yaml_rejected(client: TestClient) -> None:
    payload = [p for p in _valid_yaml_payload() if p[1][0] != "regions.yaml"]
    r = client.post("/configs", files=payload)
    assert r.status_code == 422


def test_invalid_yaml_field_rejected(client: TestClient) -> None:
    bad = _valid_yaml_payload()
    bad[0] = ("files", ("brands.yaml", b"names: []\n", "application/yaml"))  # empty -> min_length=1
    r = client.post("/configs", files=bad)
    assert r.status_code == 422


def test_non_yaml_extension_rejected(client: TestClient) -> None:
    bad = [
        *_valid_yaml_payload(),
        ("files", ("extra.json", b"{}", "application/json")),
    ]
    r = client.post("/configs", files=bad)
    assert r.status_code == 422


def test_same_content_same_id(client: TestClient) -> None:
    id_a = client.post("/configs", files=_valid_yaml_payload()).json()["config_id"]
    id_b = client.post("/configs", files=_valid_yaml_payload()).json()["config_id"]
    assert id_a == id_b
