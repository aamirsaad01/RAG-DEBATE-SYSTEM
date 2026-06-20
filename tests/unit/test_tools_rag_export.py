"""``src.tools.rag`` re-exports ``query_vector_db``."""

from __future__ import annotations

from src.tools import rag as rag_tools
from src.vector_store.query_engine import query_vector_db as direct


def test_rag_module_aliases_query_vector_db() -> None:
    assert rag_tools.query_vector_db is direct
