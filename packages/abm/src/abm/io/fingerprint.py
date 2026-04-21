"""Content-addressed fingerprints.

A ``run_id`` is
``sha256(dataset_fingerprint, config_fingerprint, code_version, seed)``.
Dataset and config are hashed separately so a manifest can attribute drift
to one or the other.

* **Dataset fingerprint** = SHA256 over the canonically ordered Parquet file
  bytes under ``datasets/{dataset_id}/``.
* **Config fingerprint** = SHA256 over the canonical JSON (sorted keys) of
  every YAML file under ``configs/{config_id}/``, hashed in filename order.
* **Code version** is the git SHA of the ``packages/abm`` subtree at build
  time. Scoping to the subtree (not the monorepo) means frontend-only PRs
  do not invalidate cached runs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

_CHUNK = 1024 * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def fingerprint_dataset(dataset_dir: Path) -> str:
    """SHA256 over all files in the dataset directory, in filename order.

    File names are part of the hash so renames propagate. Empty directory
    hashes to the SHA256 of the empty string.
    """
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"dataset directory not found: {dataset_dir}")

    entries: list[tuple[str, str]] = []
    for path in sorted(dataset_dir.rglob("*")):
        if path.is_file():
            rel = path.relative_to(dataset_dir).as_posix()
            entries.append((rel, _sha256_file(path)))

    h = hashlib.sha256()
    for rel, file_hash in entries:
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(file_hash.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def fingerprint_config(config_dir: Path) -> str:
    """SHA256 over canonical JSON of every YAML in the config directory.

    We hash the *parsed* content, not the raw YAML bytes, so whitespace /
    comment edits don't change the fingerprint.
    """
    if not config_dir.is_dir():
        raise FileNotFoundError(f"config directory not found: {config_dir}")

    entries: list[tuple[str, str]] = []
    for path in sorted(config_dir.glob("*.yaml")):
        with path.open() as fh:
            parsed = yaml.safe_load(fh) or {}
        canonical = json.dumps(parsed, sort_keys=True, separators=(",", ":"))
        entries.append((path.name, hashlib.sha256(canonical.encode("utf-8")).hexdigest()))

    h = hashlib.sha256()
    for name, content_hash in entries:
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(content_hash.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def compute_run_id(
    *,
    dataset_fingerprint: str,
    config_fingerprint: str,
    code_version: str,
    seed: int,
) -> str:
    """Compose the content-addressed run id.

    Changing any input produces a new id; equal inputs reproduce the id,
    enabling the short-circuit in :mod:`abm.routers.runs` (T2.13).
    """
    h = hashlib.sha256()
    for part in (dataset_fingerprint, config_fingerprint, code_version, str(seed)):
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


__all__ = [
    "compute_run_id",
    "fingerprint_config",
    "fingerprint_dataset",
]
