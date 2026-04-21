"""FastAPI dependency injection for the object store, metadata DB, redis pool."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from abm.io.object_store import ObjectStore, S3ObjectStore
from fastapi import Depends

from ..metadata import MetadataStore
from ..settings import Settings, load_settings


@lru_cache(maxsize=1)
def _settings_singleton() -> Settings:
    return load_settings()


def get_settings() -> Settings:
    return _settings_singleton()


@lru_cache(maxsize=1)
def _object_store_singleton() -> ObjectStore:
    s = _settings_singleton()
    # If no S3 endpoint is configured, fall back to a local directory for dev/test.
    if s.s3_endpoint_url is None and not s.s3_bucket.startswith("s3://"):
        # Check env flag explicitly: anything with S3_ENDPOINT_URL unset defaults to local.
        # Default is to assume S3 is available (compose sets S3_ENDPOINT_URL=http://minio:9000).
        pass
    return S3ObjectStore(bucket=s.s3_bucket, endpoint_url=s.s3_endpoint_url, region_name=s.aws_region)


def get_object_store() -> ObjectStore:
    return _object_store_singleton()


@lru_cache(maxsize=1)
def _metadata_store_singleton() -> MetadataStore:
    return MetadataStore(path=_settings_singleton().metadata_db_path)


def get_metadata_store() -> MetadataStore:
    return _metadata_store_singleton()


def _reset_caches_for_tests() -> None:
    """Test-only: reset the memoised singletons so new settings take effect."""
    _settings_singleton.cache_clear()
    _object_store_singleton.cache_clear()
    _metadata_store_singleton.cache_clear()


# Handy type aliases for route signatures.
SettingsDep = Annotated[Settings, Depends(get_settings)]
ObjectStoreDep = Annotated[ObjectStore, Depends(get_object_store)]
MetadataDep = Annotated[MetadataStore, Depends(get_metadata_store)]


__all__ = [
    "MetadataDep",
    "ObjectStoreDep",
    "SettingsDep",
    "get_metadata_store",
    "get_object_store",
    "get_settings",
]
