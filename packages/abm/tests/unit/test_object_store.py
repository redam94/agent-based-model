"""Test the LocalObjectStore adapter (S3 adapter covered via an integration test later)."""

from __future__ import annotations

from pathlib import Path

import pytest
from abm.io.object_store import LocalObjectStore


def test_put_get_bytes_roundtrip(tmp_path: Path) -> None:
    store = LocalObjectStore(root=tmp_path)
    store.put_bytes("datasets/x/spend.parquet", b"hello")
    assert store.get_bytes("datasets/x/spend.parquet") == b"hello"


def test_put_get_file_roundtrip(tmp_path: Path) -> None:
    store = LocalObjectStore(root=tmp_path)
    src = tmp_path / "src.bin"
    src.write_bytes(b"payload")
    store.put_file("runs/run1/artifact.bin", src)

    dest = tmp_path / "out.bin"
    store.get_file("runs/run1/artifact.bin", dest)
    assert dest.read_bytes() == b"payload"


def test_exists_and_delete(tmp_path: Path) -> None:
    store = LocalObjectStore(root=tmp_path)
    assert not store.exists("missing")
    store.put_bytes("here", b"x")
    assert store.exists("here")
    store.delete("here")
    assert not store.exists("here")
    # Idempotent delete
    store.delete("here")


def test_list_prefix_returns_relative_keys(tmp_path: Path) -> None:
    store = LocalObjectStore(root=tmp_path)
    store.put_bytes("datasets/a/one.parquet", b"1")
    store.put_bytes("datasets/a/two.parquet", b"2")
    store.put_bytes("datasets/b/one.parquet", b"3")

    a_keys = list(store.list_prefix("datasets/a"))
    assert sorted(a_keys) == ["datasets/a/one.parquet", "datasets/a/two.parquet"]

    all_keys = list(store.list_prefix("datasets"))
    assert len(all_keys) == 3


def test_list_prefix_empty_returns_empty(tmp_path: Path) -> None:
    store = LocalObjectStore(root=tmp_path)
    assert list(store.list_prefix("missing")) == []


def test_rejects_path_traversal(tmp_path: Path) -> None:
    store = LocalObjectStore(root=tmp_path / "root")
    with pytest.raises(ValueError, match=r"\.\."):
        store.put_bytes("../escape", b"bad")


def test_presigned_url_is_file_uri(tmp_path: Path) -> None:
    store = LocalObjectStore(root=tmp_path)
    store.put_bytes("x", b"1")
    url = store.presigned_url("x")
    assert url.startswith("file://")
