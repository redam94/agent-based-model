"""Test dataset / config fingerprints + run_id composition."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from abm.io import compute_run_id, fingerprint_config, fingerprint_dataset


def _write_dataset(root: Path, spend_rows: list[tuple[int, str, str, str, float]]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(spend_rows, columns=["period", "brand", "region", "channel", "spend"])
    df.to_parquet(root / "spend.parquet")
    return root


def _write_configs(root: Path, brands: list[str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "brands.yaml").write_text(f"names: {brands}\n")
    return root


def test_dataset_fingerprint_stable(tmp_path: Path) -> None:
    ds = _write_dataset(
        tmp_path / "ds1", [(0, "a", "national", "tv", 100.0), (1, "a", "national", "tv", 120.0)]
    )
    a = fingerprint_dataset(ds)
    b = fingerprint_dataset(ds)
    assert a == b
    assert len(a) == 64


def test_dataset_fingerprint_changes_on_data_edit(tmp_path: Path) -> None:
    a_path = _write_dataset(tmp_path / "a", [(0, "a", "n", "tv", 100.0)])
    b_path = _write_dataset(tmp_path / "b", [(0, "a", "n", "tv", 999.0)])
    assert fingerprint_dataset(a_path) != fingerprint_dataset(b_path)


def test_config_fingerprint_ignores_whitespace(tmp_path: Path) -> None:
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "brands.yaml").write_text("names:\n  - brand_a\n  - brand_b\n")
    (b / "brands.yaml").write_text("names: [brand_a, brand_b]\n")  # different YAML, same content
    assert fingerprint_config(a) == fingerprint_config(b)


def test_config_fingerprint_changes_on_semantic_edit(tmp_path: Path) -> None:
    a = _write_configs(tmp_path / "a", ["brand_a"])
    b = _write_configs(tmp_path / "b", ["brand_a", "brand_b"])
    assert fingerprint_config(a) != fingerprint_config(b)


def test_run_id_distinct_when_any_input_changes(tmp_path: Path) -> None:
    ds = _write_dataset(tmp_path / "ds", [(0, "a", "n", "tv", 100.0)])
    cf = _write_configs(tmp_path / "cf", ["a"])
    df = fingerprint_dataset(ds)
    cfp = fingerprint_config(cf)

    base = compute_run_id(
        dataset_fingerprint=df, config_fingerprint=cfp, code_version="abcd", seed=0
    )
    # Change seed
    assert base != compute_run_id(
        dataset_fingerprint=df, config_fingerprint=cfp, code_version="abcd", seed=1
    )
    # Change code version
    assert base != compute_run_id(
        dataset_fingerprint=df, config_fingerprint=cfp, code_version="efgh", seed=0
    )
    # Change config
    cf2 = _write_configs(tmp_path / "cf2", ["a", "b"])
    assert base != compute_run_id(
        dataset_fingerprint=df,
        config_fingerprint=fingerprint_config(cf2),
        code_version="abcd",
        seed=0,
    )


def test_dataset_fingerprint_rejects_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        fingerprint_dataset(tmp_path / "missing")


def test_config_fingerprint_rejects_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        fingerprint_config(tmp_path / "missing")
