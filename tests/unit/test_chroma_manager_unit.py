"""``src.vector_store.chroma_manager`` with mocked persistent client."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from src.vector_store import chroma_manager as cm


def test_get_chroma_path_creates_dir(tmp_path: Path) -> None:
    p = cm.get_chroma_path(tmp_path)
    assert p == tmp_path / "data" / "chroma_db"
    assert p.is_dir()


def test_get_or_create_collection_uses_cosine_metadata(tmp_path: Path) -> None:
    fake_collection = MagicMock()
    fake_client = MagicMock()
    fake_client.get_or_create_collection.return_value = fake_collection

    with patch("src.vector_store.chroma_manager.chromadb.PersistentClient", return_value=fake_client):
        coll = cm.get_or_create_collection(project_root=tmp_path)

    assert coll is fake_collection
    fake_client.get_or_create_collection.assert_called_once()
    kwargs = fake_client.get_or_create_collection.call_args.kwargs
    assert kwargs["metadata"]["hnsw:space"] == cm.COSINE_SPACE


def test_delete_collection_swallows_errors(tmp_path: Path) -> None:
    fake_client = MagicMock()
    fake_client.delete_collection.side_effect = RuntimeError("missing")

    with patch("src.vector_store.chroma_manager.get_client", return_value=fake_client):
        cm.delete_collection(project_root=tmp_path)
