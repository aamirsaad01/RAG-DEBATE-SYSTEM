"""Proponent agent with Groq and retrieval mocked."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.agents.proponent import ProponentAgent
from src.config.settings import get_project_root

_HIT = {
    "id": "doc1",
    "document": "Regulatory text",
    "metadata": {"source": "s", "doc_type": "policy"},
    "distance": 0.1,
    "score": 0.9,
}


def test_proponent_run_appends_history_and_increments_turn() -> None:
    groq = MagicMock()
    groq.generate = MagicMock(return_value="Structured pro argument.")

    agent = ProponentAgent(groq_client=groq, project_root=get_project_root())
    state = {
        "debate_topic": "Should AI be regulated?",
        "position": "pro",
        "conversation_history": [],
        "current_turn": 0,
        "max_turns": 4,
        "search_queries_used": [],
        "evidence_cited": [],
        "debate_status": "ongoing",
        "error_log": [],
    }

    with patch("src.agents.proponent.query_vector_db", return_value=[_HIT]):
        out = agent.run(state)

    assert out["current_turn"] == 1
    assert out["conversation_history"][-1]["agent"] == "proponent"
    groq.generate.assert_called_once()

