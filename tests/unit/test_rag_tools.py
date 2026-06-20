"""Tests for ``query_vector_db`` with mocked Chroma + embeddings."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from tests.conftest import make_chroma_query_result


@pytest.fixture
def project_root(tmp_path: Path) -> Path:
    return tmp_path


def test_query_vector_db_maps_scores_and_metadata(project_root: Path) -> None:
    payload = make_chroma_query_result(
        doc_texts=["first chunk", "second"],
        metas=[{"doc_type": "policy"}, {"doc_type": "research"}],
        distances=[0.5, 1.0],
        ids=["a", "b"],
    )
    coll = MagicMock()
    coll.query = MagicMock(return_value=payload)
    fake_emb = [0.0] * 384

    with (
        patch("src.vector_store.query_engine.get_or_create_collection", return_value=coll),
        patch("src.vector_store.query_engine.embed_query", return_value=fake_emb),
    ):
        from src.vector_store.query_engine import query_vector_db

        out = query_vector_db("risk governance", 5, project_root=project_root)

    assert len(out) == 2
    assert out[0]["id"] == "a"
    assert out[0]["document"] == "first chunk"
    assert out[0]["metadata"]["doc_type"] == "policy"
    assert out[0]["distance"] == pytest.approx(0.5)
    assert out[0]["score"] == pytest.approx(1.0 / (1.0 + 0.5))
    coll.query.assert_called_once()
