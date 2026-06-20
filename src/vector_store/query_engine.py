"""Semantic search over the Chroma document collection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.vector_store.chroma_manager import COLLECTION_NAME, get_or_create_collection
from src.vector_store.embeddings import embed_query


def query_vector_db(
    query: str,
    top_k: int,
    *,
    collection_name: str = COLLECTION_NAME,
    project_root: Path | None = None,
) -> list[dict[str, Any]]:
    """
    Run a similarity search for ``query``.

    Returns a list of dicts with ``document``, ``metadata``, ``distance``, and ``score``
    (higher is better for cosine-configured space).
    """
    root = project_root or Path(__file__).resolve().parents[2]
    collection = get_or_create_collection(collection_name, project_root=root, reset=False)
    q_emb = embed_query(query, project_root=root)

    results = collection.query(
        query_embeddings=[q_emb],
        n_results=max(1, top_k),
        include=["documents", "metadatas", "distances"],
    )

    ids = (results.get("ids") or [[]])[0]
    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    out: list[dict[str, Any]] = []
    for i in range(len(documents)):
        dist = float(distances[i]) if i < len(distances) and distances[i] is not None else 0.0
        # Cosine distance in Chroma is lower for better matches; map to a simple score.
        score = 1.0 / (1.0 + dist)
        meta = metadatas[i] if i < len(metadatas) else {}
        doc_id = ids[i] if i < len(ids) else None
        out.append(
            {
                "id": doc_id,
                "document": documents[i],
                "metadata": dict(meta) if meta else {},
                "distance": dist,
                "score": score,
            }
        )
    return out
