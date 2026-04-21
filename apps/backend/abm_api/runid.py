"""Content-addressed ``run_id`` resolver for the backend.

Wraps :func:`abm.io.compute_run_id` with the correctly-scoped ``code_version``.
Same ``(dataset_id, config_id, scenario_id, seed, code_version)`` -> same
``run_id``; this is what powers the idempotency short-circuit in T2.13.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from abm.io import compute_run_id


@lru_cache(maxsize=1)
def resolve_code_version(override: str | None = None) -> str:
    """Return a sha representing the currently-deployed ``packages/abm`` code.

    Three sources, in priority order:
    1. Explicit ``override`` (from env var ``ABM_CODE_VERSION`` at startup).
    2. ``packages/abm/src/abm/__init__.py`` + every ``.py`` under ``abm/`` —
       hashed in filename order (stable across machines; picks up local edits).
    3. Fallback constant so tests and first-run cases don't explode.
    """
    if override:
        return override

    abm_root = Path(__file__).resolve().parents[3] / "packages" / "abm" / "src" / "abm"
    if not abm_root.is_dir():
        return "unknown"

    h = hashlib.sha256()
    for path in sorted(abm_root.rglob("*.py")):
        rel = path.relative_to(abm_root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\n")
    # Short digest keeps manifests readable.
    return h.hexdigest()[:16]


def reset_code_version_cache_for_tests() -> None:
    resolve_code_version.cache_clear()


def make_run_id(
    *,
    dataset_fingerprint: str,
    config_fingerprint: str,
    seed: int,
    scenario_id: str | None,
    code_version: str,
) -> str:
    """Compute the run id. ``scenario_id`` is folded into the config hash so
    the same (dataset, base config, scenario) always reproduces the same run.
    """
    # Fold scenario_id into the config hash. ``None`` => no scenario; empty
    # string. This keeps the run_id stable across baseline calls.
    scenario_salt = scenario_id or ""
    cfg_combined = hashlib.sha256(
        f"{config_fingerprint}::{scenario_salt}".encode()
    ).hexdigest()
    return compute_run_id(
        dataset_fingerprint=dataset_fingerprint,
        config_fingerprint=cfg_combined,
        code_version=code_version,
        seed=seed,
    )


__all__ = [
    "make_run_id",
    "reset_code_version_cache_for_tests",
    "resolve_code_version",
]
