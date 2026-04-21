"""Worker-side helpers: load datasets + configs from object store.

Keeps the worker task file focused on orchestration. Everything here is
sync — arq runs in an async event loop but these helpers are CPU-bound
IO that we run via ``asyncio.to_thread`` where needed.
"""

from __future__ import annotations

import io
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from abm.config import ConfigBundle, load_configs
from abm.io.adapter import DatasetFrames
from abm.io.object_store import ObjectStore

_FRAME_FILES = {
    "spend": "spend.parquet",
    "price": "price.parquet",
    "macro": "macro.parquet",
    "agents": "agents.parquet",
    "agent_channel_prefs": "agent_channel_prefs.parquet",
    "agent_brand_affinity": "agent_brand_affinity.parquet",
}


@dataclass(frozen=True)
class DatasetLoadResult:
    frames: DatasetFrames
    manifest: dict[str, str]     # frame name -> object key


def load_dataset(store: ObjectStore, dataset_id: str) -> DatasetLoadResult:
    """Download parquet files under ``datasets/{dataset_id}/`` and assemble frames.

    Required frames: ``spend``, ``price``, ``agents``, ``agent_channel_prefs``,
    ``agent_brand_affinity``. ``macro`` is optional.
    """

    def _read(key: str) -> pd.DataFrame:
        blob = store.get_bytes(key)
        return pd.read_parquet(io.BytesIO(blob))

    prefix = f"datasets/{dataset_id}/"
    manifest: dict[str, str] = {}

    def path(name: str) -> str:
        filename = _FRAME_FILES[name]
        manifest[name] = prefix + filename
        return prefix + filename

    spend = _read(path("spend"))
    price = _read(path("price"))
    agents = _read(path("agents"))
    prefs = _read(path("agent_channel_prefs"))
    aff = _read(path("agent_brand_affinity"))

    # Macro is optional; only read if the key exists.
    macro_key = prefix + _FRAME_FILES["macro"]
    macro: pd.DataFrame | None = None
    if store.exists(macro_key):
        macro = _read(macro_key)
        manifest["macro"] = macro_key

    frames = DatasetFrames(
        spend=spend,
        price=price,
        macro=macro,
        agents=agents,
        agent_channel_prefs=prefs,
        agent_brand_affinity=aff,
    )
    return DatasetLoadResult(frames=frames, manifest=manifest)


def load_config_bundle(store: ObjectStore, config_id: str) -> ConfigBundle:
    """Download every YAML under ``configs/{config_id}/`` and run the loader."""
    prefix = f"configs/{config_id}/"
    yaml_keys = sorted(k for k in store.list_prefix(prefix) if k.endswith(".yaml"))
    if not yaml_keys:
        raise FileNotFoundError(f"no YAML files found under {prefix!r}")

    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        for key in yaml_keys:
            filename = key.rsplit("/", 1)[-1]
            (base / filename).write_bytes(store.get_bytes(key))
        return load_configs(base)


def write_dataframe_parquet(
    store: ObjectStore, key: str, df: pd.DataFrame
) -> int:
    """Serialise ``df`` to parquet and upload. Returns bytes written."""
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    data = buf.getvalue()
    store.put_bytes(key, data, content_type="application/x-parquet")
    return len(data)


def write_json(store: ObjectStore, key: str, payload: Mapping[str, object]) -> int:
    """Serialise ``payload`` as JSON and upload."""
    data = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    store.put_bytes(key, data, content_type="application/json")
    return len(data)


__all__ = [
    "DatasetLoadResult",
    "load_config_bundle",
    "load_dataset",
    "write_dataframe_parquet",
    "write_json",
]
