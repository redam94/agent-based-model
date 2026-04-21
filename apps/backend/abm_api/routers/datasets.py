"""``/datasets`` router: upload tabular data, fingerprint, store.

Uploads arrive as multipart ``files`` — one parquet file per frame, named
``{kind}.parquet``. Each file is pandera-validated on upload; invalid
frames -> 422 with field-level errors. The dataset fingerprint is the
SHA256 over the canonicalised (sorted) concatenation of file hashes.
"""

from __future__ import annotations

import hashlib
import io
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import pandera.pandas as pa_pd
from abm.io import schemas
from abm_contracts import DatasetInfo, DatasetSummary, FrameKind, StoredFrame
from fastapi import APIRouter, File, HTTPException, UploadFile, status

from ..deps.stores import MetadataDep, ObjectStoreDep
from ..metadata import DatasetRecord

router = APIRouter(prefix="/datasets", tags=["datasets"])


_KIND_TO_SCHEMA: dict[FrameKind, type[pa_pd.DataFrameModel]] = {
    "spend": schemas.SpendFrame,
    "price": schemas.PriceFrame,
    "macro": schemas.MacroFrame,
    "agents": schemas.AgentFrame,
    "agent_channel_prefs": schemas.AgentChannelPrefs,
    "agent_brand_affinity": schemas.AgentBrandAffinity,
    "agent_price_sensitivity": schemas.AgentPriceSensitivity,
    "agent_brand_access": schemas.AgentBrandAccess,
    "creative_flighting": schemas.CreativeFlightingFrame,
    "brand_sales_target": schemas.BrandSalesTarget,
    "brand_share_target": schemas.BrandShareTarget,
    "funnel_target": schemas.FunnelTarget,
    "switching_target": schemas.SwitchingTarget,
}


_REQUIRED_KINDS: set[FrameKind] = {
    "spend",
    "price",
    "agents",
    "agent_channel_prefs",
    "agent_brand_affinity",
}


def _parse_kind(filename: str) -> FrameKind:
    """Infer a ``FrameKind`` from ``<kind>.parquet`` filename."""
    stem = filename.removesuffix(".parquet").removesuffix(".pq")
    if stem not in _KIND_TO_SCHEMA:
        raise HTTPException(
            status_code=422,
            detail=f"unknown frame kind in filename {filename!r}; expected one of {sorted(_KIND_TO_SCHEMA)}",
        )
    return stem


def _fingerprint_frames(file_hashes: dict[str, str]) -> str:
    """Combine per-file SHA256 hashes into a single dataset fingerprint."""
    h = hashlib.sha256()
    for name in sorted(file_hashes):
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(file_hashes[name].encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


@router.post("", response_model=DatasetInfo, status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    store: ObjectStoreDep,
    metadata: MetadataDep,
    files: list[UploadFile] = File(..., description="One parquet per frame (filename => kind)."),
    name: str | None = None,
) -> DatasetInfo:
    """Validate parquet uploads, fingerprint, persist to object store + DB."""

    if not files:
        raise HTTPException(status_code=422, detail="no files uploaded")

    # First pass: read, validate, record bytes + hash + row counts.
    validated: dict[FrameKind, tuple[bytes, int, str]] = {}
    for upload in files:
        if not upload.filename:
            raise HTTPException(status_code=422, detail="upload missing filename")
        kind = _parse_kind(upload.filename)
        if kind in validated:
            raise HTTPException(
                status_code=422, detail=f"duplicate frame for kind {kind!r}"
            )
        blob = await upload.read()
        try:
            df = pd.read_parquet(io.BytesIO(blob))
        except Exception as exc:
            raise HTTPException(
                status_code=422, detail=f"{upload.filename}: not readable as parquet ({exc})"
            ) from exc
        schema = _KIND_TO_SCHEMA[kind]
        try:
            schema.validate(df)
        except pa_pd.errors.SchemaError as exc:
            raise HTTPException(
                status_code=422, detail=f"{upload.filename}: {exc}"
            ) from exc
        validated[kind] = (blob, len(df), hashlib.sha256(blob).hexdigest())

    missing = _REQUIRED_KINDS - validated.keys()
    if missing:
        raise HTTPException(
            status_code=422, detail=f"missing required frames: {sorted(missing)}"
        )

    fingerprint = _fingerprint_frames({k: v[2] for k, v in validated.items()})
    dataset_id = fingerprint
    prefix = f"datasets/{dataset_id}/"

    # Second pass: upload the files + assemble the response.
    stored_frames: list[StoredFrame] = []
    frames_manifest: list[dict[str, Any]] = []
    for kind, (blob, n_rows, _hash) in validated.items():
        key = f"{prefix}{kind}.parquet"
        store.put_bytes(key, blob, content_type="application/x-parquet")
        stored = StoredFrame(kind=kind, object_key=key, size_bytes=len(blob), n_rows=n_rows)
        stored_frames.append(stored)
        frames_manifest.append(stored.model_dump())

    created_at = datetime.now(UTC)
    metadata.upsert_dataset(
        DatasetRecord(
            dataset_id=dataset_id,
            fingerprint=fingerprint,
            name=name,
            created_at=created_at,
            frames=frames_manifest,
        )
    )

    return DatasetInfo(
        dataset_id=dataset_id,
        fingerprint=fingerprint,
        name=name,
        created_at=created_at,
        frames=stored_frames,
    )


@router.get("", response_model=list[DatasetSummary])
def list_datasets(
    metadata: MetadataDep,
    limit: int = 50,
    offset: int = 0,
) -> list[DatasetSummary]:
    records = metadata.list_datasets(limit=limit, offset=offset)
    return [
        DatasetSummary(
            dataset_id=r.dataset_id,
            name=r.name,
            created_at=r.created_at,
            n_frames=len(r.frames),
        )
        for r in records
    ]


@router.get("/{dataset_id}", response_model=DatasetInfo)
def get_dataset(dataset_id: str, metadata: MetadataDep) -> DatasetInfo:
    rec = metadata.get_dataset(dataset_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"dataset {dataset_id!r} not found")
    return DatasetInfo(
        dataset_id=rec.dataset_id,
        fingerprint=rec.fingerprint,
        name=rec.name,
        created_at=rec.created_at,
        frames=[StoredFrame.model_validate(f) for f in rec.frames],
    )
