"""Study manifest writer (T5.11).

Every completed study writes a manifest that fully specifies its inputs
and outputs, so re-running it is one command. The manifest includes:

* ``code_version`` -- sha of the ``packages/abm`` subtree (from the
  existing fingerprint machinery used by the calibration run_id).
* ``dataset_fp`` / ``config_fp`` -- dataset + config fingerprints, when
  the study ran against a validated dataset.
* ``study_type`` + ``study_config`` -- the study's own hyperparameters
  so a re-run uses identical knobs.
* ``seed_sequence`` -- RNG seeds consumed by the study.
* ``artifacts`` -- map from artifact name -> S3 key / path.
* ``worker_image_digest`` -- optional; caller supplies when running in
  a containerised worker so the image is pinned.

Reproducibility contract: given the manifest JSON, you can re-run the
study deterministically from the same codebase + dataset. Resist the
urge to include run-time state (timing, cpu info) here -- that belongs
in a separate run-log, not the manifest.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["StudyManifest", "write_study_manifest"]


@dataclass(frozen=True)
class StudyManifest:
    study_type: str
    """Label: 'sobol', 'uq_fan_chart', 'power_curve', 'optimization', etc."""
    study_config: Mapping[str, Any]
    """Hyperparameters serialised as plain dict (must round-trip JSON)."""
    code_version: str
    dataset_fp: str | None
    config_fp: str | None
    seed_sequence: Sequence[int]
    artifacts: Mapping[str, str]
    """name -> path or S3 key for every output."""
    worker_image_digest: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)
    """Open slot for future additions without breaking the JSON schema."""

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "study_type": self.study_type,
            "study_config": dict(self.study_config),
            "code_version": self.code_version,
            "dataset_fp": self.dataset_fp,
            "config_fp": self.config_fp,
            "seed_sequence": list(self.seed_sequence),
            "artifacts": dict(self.artifacts),
            "worker_image_digest": self.worker_image_digest,
            "extra": dict(self.extra),
        }


def write_study_manifest(
    manifest: StudyManifest, path: str | Path
) -> None:
    """Write the manifest as indented JSON, creating parents as needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        json.dump(manifest.to_json_dict(), f, indent=2, default=_default)


def _default(obj: Any) -> Any:
    # Fallback: let dataclasses serialise, otherwise str() it.
    try:
        return asdict(obj)
    except TypeError:
        return str(obj)
