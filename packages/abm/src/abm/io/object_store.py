"""Object store protocol + S3/MinIO + local-filesystem adapters.

A minimal surface the api and worker both consume:

* ``put_bytes(key, data)`` / ``get_bytes(key)``
* ``put_file(key, path)`` / ``get_file(key, path)``
* ``exists(key)``, ``delete(key)``
* ``list_prefix(prefix)``
* ``presigned_url(key, expires_seconds)``

Two concrete implementations:

* :class:`S3ObjectStore` — wraps ``boto3``; works against AWS S3 and
  MinIO (by pointing ``endpoint_url`` at the MinIO service). This is
  what dev compose, CI, and production use.
* :class:`LocalObjectStore` — writes into a base directory. Used by
  unit tests so storage flows don't require MinIO running.

Both adapters implement the same :class:`ObjectStore` protocol so code
paths are identical across test and prod.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


class ObjectStore(Protocol):
    """Minimal object-store surface consumed by the api and worker."""

    def put_bytes(self, key: str, data: bytes, *, content_type: str | None = None) -> None: ...

    def get_bytes(self, key: str) -> bytes: ...

    def put_file(self, key: str, path: Path, *, content_type: str | None = None) -> None: ...

    def get_file(self, key: str, dest: Path) -> None: ...

    def exists(self, key: str) -> bool: ...

    def delete(self, key: str) -> None: ...

    def list_prefix(self, prefix: str) -> Iterable[str]: ...

    def presigned_url(self, key: str, *, expires_seconds: int = 3600) -> str: ...


# ---------------------------------------------------------------------------
# Local filesystem (tests, dev laptop without MinIO)
# ---------------------------------------------------------------------------


@dataclass
class LocalObjectStore:
    """Filesystem-backed store. Great for unit tests; not for production."""

    root: Path

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        # Normalise away leading slashes; keep the relative layout.
        rel = key.lstrip("/")
        # Reject path traversal via '..' to avoid writing outside the root.
        if ".." in Path(rel).parts:
            raise ValueError(f"invalid key containing '..': {key!r}")
        return self.root / rel

    def put_bytes(self, key: str, data: bytes, *, content_type: str | None = None) -> None:
        del content_type
        p = self._resolve(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def get_bytes(self, key: str) -> bytes:
        return self._resolve(key).read_bytes()

    def put_file(self, key: str, path: Path, *, content_type: str | None = None) -> None:
        del content_type
        dest = self._resolve(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)

    def get_file(self, key: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self._resolve(key), dest)

    def exists(self, key: str) -> bool:
        return self._resolve(key).is_file()

    def delete(self, key: str) -> None:
        p = self._resolve(key)
        if p.exists():
            p.unlink()

    def list_prefix(self, prefix: str) -> Iterable[str]:
        base = self._resolve(prefix)
        root = self.root
        if base.is_file():
            yield str(base.relative_to(root)).replace(os.sep, "/")
            return
        if not base.exists():
            return
        for child in sorted(base.rglob("*")):
            if child.is_file():
                yield str(child.relative_to(root)).replace(os.sep, "/")

    def presigned_url(self, key: str, *, expires_seconds: int = 3600) -> str:
        del expires_seconds
        # Best-effort file:// URL; browsers won't follow this, but tests use it.
        return f"file://{self._resolve(key).absolute()}"


# ---------------------------------------------------------------------------
# S3 / MinIO (boto3)
# ---------------------------------------------------------------------------


@dataclass
class S3ObjectStore:
    """boto3-backed adapter. Works with AWS S3 and with MinIO via ``endpoint_url``.

    Credentials come from the standard boto3 chain (env vars in our compose
    setup -- AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY). ``endpoint_url`` is
    pulled from the ``S3_ENDPOINT_URL`` env var if not given explicitly.
    """

    bucket: str
    endpoint_url: str | None = None
    region_name: str = "us-east-1"

    def _client(self) -> Any:
        # Lazy import so LocalObjectStore users don't need boto3 installed.
        import boto3  # noqa: PLC0415

        return boto3.client(
            "s3",
            endpoint_url=self.endpoint_url or os.environ.get("S3_ENDPOINT_URL"),
            region_name=self.region_name,
        )

    def put_bytes(self, key: str, data: bytes, *, content_type: str | None = None) -> None:
        kwargs: dict[str, Any] = {"Bucket": self.bucket, "Key": key, "Body": data}
        if content_type:
            kwargs["ContentType"] = content_type
        self._client().put_object(**kwargs)

    def get_bytes(self, key: str) -> bytes:
        resp = self._client().get_object(Bucket=self.bucket, Key=key)
        body: bytes = resp["Body"].read()
        return body

    def put_file(self, key: str, path: Path, *, content_type: str | None = None) -> None:
        extra: dict[str, Any] = {}
        if content_type:
            extra["ContentType"] = content_type
        self._client().upload_file(str(path), self.bucket, key, ExtraArgs=extra or None)

    def get_file(self, key: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        self._client().download_file(self.bucket, key, str(dest))

    def exists(self, key: str) -> bool:
        try:
            self._client().head_object(Bucket=self.bucket, Key=key)
        except Exception as exc:
            # boto3 raises ClientError with a 404; catch broadly to avoid a
            # direct botocore dep here.
            if "404" in str(exc) or "NotFound" in str(exc):
                return False
            raise
        return True

    def delete(self, key: str) -> None:
        self._client().delete_object(Bucket=self.bucket, Key=key)

    def list_prefix(self, prefix: str) -> Iterable[str]:
        client = self._client()
        token: str | None = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": self.bucket, "Prefix": prefix}
            if token:
                kwargs["ContinuationToken"] = token
            resp = client.list_objects_v2(**kwargs)
            for obj in resp.get("Contents", []):
                yield str(obj["Key"])
            if not resp.get("IsTruncated"):
                break
            token = resp.get("NextContinuationToken")

    def presigned_url(self, key: str, *, expires_seconds: int = 3600) -> str:
        url: str = self._client().generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=expires_seconds,
        )
        return url


__all__ = [
    "LocalObjectStore",
    "ObjectStore",
    "S3ObjectStore",
]
