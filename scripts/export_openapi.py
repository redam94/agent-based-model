"""Emit ``docs/openapi.json`` from the live FastAPI app.

Run::

    .venv/bin/python scripts/export_openapi.py

The frontend TS client generator (T6.2) reads ``docs/openapi.json``; CI
diffs this file on each PR to catch accidental API surface changes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "apps" / "backend"))
sys.path.insert(0, str(REPO_ROOT / "packages" / "abm" / "src"))
sys.path.insert(0, str(REPO_ROOT / "packages" / "contracts" / "src"))


def main() -> None:
    from abm_api.main import app

    schema = app.openapi()
    out = REPO_ROOT / "docs" / "openapi.json"
    out.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
