"""Shared pytest fixtures: mocked Chroma, LLM clients, and sample graph state."""

from __future__ import annotations

from typing import Any, cast
from unittest.mock import MagicMock

import pytest

from src.graph.state import DebateState

# ---------------------------------------------------------------------------
# Sample Chroma query payload (shape Chroma returns)
# ---------------------------------------------------------------------------


def make_chroma_query_result(
    *,
    doc_texts: list[str] | None = None,
    metas: list[dict[str, Any]] | None = None,
    distances: list[float] | None = None,
    ids: list[str] | None = None,
) -> dict[str, Any]:
    n = len(doc_texts or ["alpha", "bravo"])
    doc_texts = doc_texts or ["alpha", "bravo"]
    metas = metas or [{"src": f"m{i}"} for i in range(n)]
    distances = distances or [0.1 * (i + 1) for i in range(n)]
    ids = ids or [f"id_{i}" for i in range(n)]
    return {
        "ids": [ids],
        "documents": [doc_texts],
        "metadatas": [metas],
        "distances": [distances],
    }


@pytest.fixture
def mock_chroma_query_payload() -> dict[str, Any]:
    """Return value for ``collection.query`` matching Chroma's nested-list shape."""
    return make_chroma_query_result()


@pytest.fixture
def mock_chroma_collection(mock_chroma_query_payload: dict[str, Any]) -> MagicMock:
    """Fake Chroma collection with deterministic ``query`` output."""
    coll = MagicMock()
    coll.query = MagicMock(return_value=mock_chroma_query_payload)
    return coll


@pytest.fixture
def sample_debate_state() -> DebateState:
    """Minimal valid :class:`DebateState` snapshot for graph/agents."""
    return cast(
        DebateState,
        {
            "debate_topic": "Should AI be regulated?",
            "position": "pro",
            "conversation_history": [
                {
                    "turn": 0,
                    "agent": "proponent",
                    "argument": "Example argument.",
                    "citations": [],
                },
            ],
            "current_turn": 1,
            "max_turns": 4,
            "search_queries_used": [],
            "evidence_cited": [],
            "debate_status": "ongoing",
            "error_log": [],
            "adjudicator_verdict": None,
            "adjudicator_provider": "groq",
        },
    )


@pytest.fixture
def canned_groq_text() -> str:
    return "Canned Groq completion with grounded citations."


@pytest.fixture
def canned_gemini_text() -> str:
    return "Canned Gemini completion challenging prior claims."


@pytest.fixture
def mock_groq_client(canned_groq_text: str) -> MagicMock:
    """Groq-like client: ``generate`` returns a fixed string (no HTTP)."""
    m = MagicMock()
    m.generate = MagicMock(return_value=canned_groq_text)
    return m


@pytest.fixture
def mock_gemini_client(canned_gemini_text: str) -> MagicMock:
    """Gemini-like client: ``generate`` returns a fixed string (no HTTP)."""
    m = MagicMock()
    m.generate = MagicMock(return_value=canned_gemini_text)
    return m
