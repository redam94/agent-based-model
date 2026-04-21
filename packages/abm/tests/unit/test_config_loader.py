"""Test the YAML loader: accepts valid bundles, reports errors by file+field."""

from __future__ import annotations

from pathlib import Path

import pytest
from abm.config import ConfigLoadError, load_configs


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _valid_bundle(root: Path) -> None:
    _write(root / "brands.yaml", "names: [brand_a, brand_b]\n")
    _write(root / "regions.yaml", "names: [national]\n")
    _write(
        root / "channels.yaml",
        """
names: [tv, digital]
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
  digital:
    name: digital
    cpm_reference: 8.0
    adstock_decay_prior_mean: 0.3
    adstock_decay_prior_sd: 0.1
    hill_shape_prior_mean: 1.2
    hill_shape_prior_sd: 0.3
    hill_half_sat_prior_mean: 1.0
    hill_half_sat_prior_sd: 0.3
""",
    )
    _write(root / "frequency_caps.yaml", "caps:\n  tv: 3\n  digital: 8\n")


def test_load_valid_bundle(tmp_path: Path) -> None:
    root = tmp_path / "cfg"
    _valid_bundle(root)
    bundle = load_configs(root)
    assert bundle.brands.names == ("brand_a", "brand_b")
    assert bundle.channels.names == ("tv", "digital")
    assert bundle.frequency_caps.caps["tv"] == 3
    # Defaults populated for absent optional files
    assert bundle.products.names == ("default",)
    assert bundle.priors is not None


def test_missing_required_file_surfaces_error(tmp_path: Path) -> None:
    root = tmp_path / "cfg"
    _valid_bundle(root)
    (root / "regions.yaml").unlink()  # remove required file

    with pytest.raises(ConfigLoadError) as exc:
        load_configs(root)
    errs = exc.value.errors
    assert any(e.file == "regions.yaml" and e.kind == "io" for e in errs)


def test_aggregates_errors_across_files(tmp_path: Path) -> None:
    root = tmp_path / "cfg"
    _valid_bundle(root)
    # Corrupt two files.
    _write(root / "brands.yaml", "names: []\n")  # fails min_length=1
    _write(root / "frequency_caps.yaml", "caps: not-a-dict\n")

    with pytest.raises(ConfigLoadError) as exc:
        load_configs(root)
    files_reported = {e.file for e in exc.value.errors}
    assert "brands.yaml" in files_reported
    assert "frequency_caps.yaml" in files_reported


def test_malformed_yaml_reports_shape_error(tmp_path: Path) -> None:
    root = tmp_path / "cfg"
    _valid_bundle(root)
    # List at top-level instead of mapping.
    _write(root / "brands.yaml", "- one\n- two\n")

    with pytest.raises(ConfigLoadError) as exc:
        load_configs(root)
    assert any(
        e.file == "brands.yaml" and e.kind == "yaml_shape" for e in exc.value.errors
    )


def test_nonexistent_directory(tmp_path: Path) -> None:
    with pytest.raises(ConfigLoadError) as exc:
        load_configs(tmp_path / "does-not-exist")
    assert exc.value.errors[0].kind == "io"


def test_field_error_carries_location(tmp_path: Path) -> None:
    """ValidationError locations are preserved file+loc so we can point at bad fields."""
    root = tmp_path / "cfg"
    _valid_bundle(root)
    # Break a single field deep inside a channel.
    _write(
        root / "channels.yaml",
        """
names: [tv]
channels:
  tv:
    name: tv
    cpm_reference: -1.0
    adstock_decay_prior_mean: 0.5
    adstock_decay_prior_sd: 0.15
    hill_shape_prior_mean: 1.5
    hill_shape_prior_sd: 0.5
    hill_half_sat_prior_mean: 1.0
    hill_half_sat_prior_sd: 0.3
""",
    )

    with pytest.raises(ConfigLoadError) as exc:
        load_configs(root)
    msgs = [e for e in exc.value.errors if e.file == "channels.yaml"]
    assert any("cpm_reference" in str(p) for e in msgs for p in e.loc)
