"""``/configs`` router: upload YAML bundle, pydantic-validate, store.

Bundle uploads arrive as multipart ``files``, one YAML per analyst knob
(brands.yaml, regions.yaml, channels.yaml, frequency_caps.yaml, plus
optional priors/bounds/creative_priors/products). The loader validates
via pydantic; errors surface per file+field.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml
from abm.config import ConfigLoadError, load_configs
from abm_contracts import ConfigInfo, ConfigSummary, StoredYamlFile
from fastapi import APIRouter, File, HTTPException, UploadFile, status

from ..deps.stores import MetadataDep, ObjectStoreDep
from ..metadata import ConfigRecord

router = APIRouter(prefix="/configs", tags=["configs"])


def _canonical_yaml_hash(text: str) -> str:
    """Hash the parsed YAML content, not the raw bytes, so comment/whitespace edits don't change the id."""
    parsed = yaml.safe_load(text) or {}
    canonical = json.dumps(parsed, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _fingerprint_bundle(file_hashes: dict[str, str]) -> str:
    h = hashlib.sha256()
    for name in sorted(file_hashes):
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(file_hashes[name].encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


@router.post("", response_model=ConfigInfo, status_code=status.HTTP_201_CREATED)
async def upload_config_bundle(
    store: ObjectStoreDep,
    metadata: MetadataDep,
    files: list[UploadFile] = File(..., description="YAML bundle; one file per config model."),
    name: str | None = None,
) -> ConfigInfo:
    """Validate a YAML bundle via the pydantic loader; persist to object store + DB."""

    if not files:
        raise HTTPException(status_code=422, detail="no files uploaded")

    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        file_hashes: dict[str, str] = {}
        file_bytes: dict[str, bytes] = {}
        for upload in files:
            if not upload.filename or not upload.filename.endswith(".yaml"):
                raise HTTPException(
                    status_code=422,
                    detail=f"all files must be .yaml; got {upload.filename!r}",
                )
            filename = Path(upload.filename).name
            if filename in file_bytes:
                raise HTTPException(
                    status_code=422, detail=f"duplicate YAML file {filename!r}"
                )
            blob = await upload.read()
            text = blob.decode("utf-8")
            try:
                file_hashes[filename] = _canonical_yaml_hash(text)
            except yaml.YAMLError as exc:
                raise HTTPException(
                    status_code=422, detail=f"{filename}: YAML parse error ({exc})"
                ) from exc
            file_bytes[filename] = blob
            (base / filename).write_text(text)

        # Validate bundle via the canonical loader — this raises ConfigLoadError
        # on missing required files or field-level failures.
        try:
            load_configs(base)
        except ConfigLoadError as exc:
            raise HTTPException(
                status_code=422,
                detail=[
                    {"file": e.file, "loc": list(e.loc), "msg": e.msg, "kind": e.kind}
                    for e in exc.errors
                ],
            ) from exc

    fingerprint = _fingerprint_bundle(file_hashes)
    config_id = fingerprint
    prefix = f"configs/{config_id}/"

    stored_files: list[StoredYamlFile] = []
    files_manifest: list[dict[str, Any]] = []
    for filename, blob in file_bytes.items():
        key = f"{prefix}{filename}"
        store.put_bytes(key, blob, content_type="application/yaml")
        stored = StoredYamlFile(filename=filename, object_key=key, size_bytes=len(blob))
        stored_files.append(stored)
        files_manifest.append(stored.model_dump())

    created_at = datetime.now(UTC)
    metadata.upsert_config(
        ConfigRecord(
            config_id=config_id,
            fingerprint=fingerprint,
            name=name,
            created_at=created_at,
            files=files_manifest,
        )
    )

    return ConfigInfo(
        config_id=config_id,
        fingerprint=fingerprint,
        name=name,
        created_at=created_at,
        files=stored_files,
    )


@router.get("", response_model=list[ConfigSummary])
def list_configs_route(
    metadata: MetadataDep,
    limit: int = 50,
    offset: int = 0,
) -> list[ConfigSummary]:
    records = metadata.list_configs(limit=limit, offset=offset)
    return [
        ConfigSummary(
            config_id=r.config_id,
            name=r.name,
            created_at=r.created_at,
            n_files=len(r.files),
        )
        for r in records
    ]


@router.get("/{config_id}", response_model=ConfigInfo)
def get_config(config_id: str, metadata: MetadataDep) -> ConfigInfo:
    rec = metadata.get_config(config_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"config {config_id!r} not found")
    return ConfigInfo(
        config_id=rec.config_id,
        fingerprint=rec.fingerprint,
        name=rec.name,
        created_at=rec.created_at,
        files=[StoredYamlFile.model_validate(f) for f in rec.files],
    )
