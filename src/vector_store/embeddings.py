"""SentenceTransformer embeddings for ``all-MiniLM-L6-v2``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config.loader import load_project_yaml
from src.config.settings import get_project_root


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Chunking/tokenization: align with embedding context window (BERT-style limit).
MAX_SEQ_LENGTH = 512


def _embedding_settings(project_root: Path | None = None) -> dict[str, Any]:
    root = project_root or get_project_root()
    cfg = load_project_yaml("config/embedding_config.yaml", project_root=root)
    emb = cfg.get("embeddings") or {}
    return {
        "model_name": emb.get("model_name", DEFAULT_MODEL),
        "device": emb.get("device", "cpu"),
        "cache_folder": emb.get("cache_folder") or str(Path.home() / ".cache" / "huggingface"),
    }


@lru_cache(maxsize=1)
def _load_model(model_name: str, device: str, cache_folder: str) -> SentenceTransformer:
    model = SentenceTransformer(
        model_name,
        device=device,
        cache_folder=cache_folder,
    )
    # Match chunk size (512); MiniLM supports BERT-length contexts.
    model.max_seq_length = MAX_SEQ_LENGTH
    return model


def get_sentence_transformer(project_root: Path | None = None) -> SentenceTransformer:
    """Return a cached ``SentenceTransformer`` configured from ``embedding_config.yaml``."""
    s = _embedding_settings(project_root)
    return _load_model(s["model_name"], s["device"], s["cache_folder"])


def embed_texts(
    texts: list[str],
    *,
    project_root: Path | None = None,
    batch_size: int = 32,
    normalize_embeddings: bool = True,
) -> np.ndarray:
    """Embed a list of strings; returns shape ``(n, dim)`` float32 array."""
    model = get_sentence_transformer(project_root)
    return model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=normalize_embeddings,
        show_progress_bar=len(texts) > batch_size,
    )


def embed_query(text: str, *, project_root: Path | None = None) -> list[float]:
    """Embed a single query; returns a flat list for Chroma ``query_embeddings``."""
    vec = embed_texts([text], project_root=project_root)[0]
    return vec.astype(np.float32).tolist()


def clear_embedder_cache() -> None:
    """Release the cached model (e.g. before tests reload config)."""
    _load_model.cache_clear()
