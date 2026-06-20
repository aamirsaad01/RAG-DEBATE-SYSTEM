"""Persistent ChromaDB client rooted at ``data/chroma_db``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection

from src.config.settings import get_project_root

COLLECTION_NAME = "documents"
COSINE_SPACE = "cosine"


def get_chroma_path(project_root: Path | None = None) -> Path:
    """Directory where Chroma persists SQLite + indexes."""
    root = project_root or get_project_root()
    path = root / "data" / "chroma_db"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_client(project_root: Path | None = None) -> Any:
    """Return a persistent Chroma client."""
    path = get_chroma_path(project_root)
    return chromadb.PersistentClient(path=str(path.resolve()))


def get_or_create_collection(
    name: str = COLLECTION_NAME,
    *,
    project_root: Path | None = None,
    reset: bool = False,
) -> Collection:
    """Return the main document collection, optionally dropping it first."""
    client = get_client(project_root)
    if reset:
        try:
            client.delete_collection(name)
        except Exception:
            pass
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": COSINE_SPACE},
    )


def delete_collection(name: str = COLLECTION_NAME, *, project_root: Path | None = None) -> None:
    """Remove a collection by name (no-op if missing)."""
    client = get_client(project_root)
    try:
        client.delete_collection(name)
    except Exception:
        pass
