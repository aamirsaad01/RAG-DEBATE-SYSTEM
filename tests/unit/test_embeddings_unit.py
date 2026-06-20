"""Lightweight tests for ``src.vector_store.embeddings`` without loading HF weights."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.vector_store import embeddings as emb


@pytest.fixture(autouse=True)
def clear_model_cache() -> None:
    emb._load_model.cache_clear()
    yield
    emb._load_model.cache_clear()


def test_embed_query_returns_list_of_floats(tmp_path: Path) -> None:
    fake_vec = np.array([[0.25, 0.5, 0.75]], dtype=np.float32)

    with patch("src.vector_store.embeddings.embed_texts", return_value=fake_vec):
        out = emb.embed_query("hello", project_root=tmp_path)

    assert isinstance(out, list)
    assert len(out) == 3
    assert out[0] == pytest.approx(0.25)


def test_clear_embedder_cache_does_not_raise() -> None:
    emb.clear_embedder_cache()
