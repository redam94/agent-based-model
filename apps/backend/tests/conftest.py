"""Backend test fixtures: tmp object store + metadata DB + TestClient."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from abm.io.object_store import LocalObjectStore, ObjectStore
from fastapi.testclient import TestClient


@pytest.fixture
def storage_root(tmp_path: Path) -> Path:
    return tmp_path / "objstore"


@pytest.fixture
def metadata_db_path(tmp_path: Path) -> Path:
    return tmp_path / "metadata.sqlite3"


@pytest.fixture
def object_store(storage_root: Path) -> LocalObjectStore:
    return LocalObjectStore(root=storage_root)


@pytest.fixture
def client(
    storage_root: Path, metadata_db_path: Path, object_store: LocalObjectStore
) -> Iterator[TestClient]:
    """Build a TestClient against the app with overridden dependencies."""
    from abm_api.deps.stores import (
        _reset_caches_for_tests,
        get_metadata_store,
        get_object_store,
    )
    from abm_api.main import app
    from abm_api.metadata import MetadataStore

    _reset_caches_for_tests()

    md = MetadataStore(path=metadata_db_path)

    def override_store() -> ObjectStore:
        return object_store

    def override_metadata() -> MetadataStore:
        return md

    app.dependency_overrides[get_object_store] = override_store
    app.dependency_overrides[get_metadata_store] = override_metadata
    try:
        with TestClient(app) as c:
            yield c
    finally:
        app.dependency_overrides.clear()
        _reset_caches_for_tests()
