"""Opponent agent with Gemini and retrieval mocked."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.agents.opponent import OpponentAgent
from src.config.settings import get_project_root

_HIT = {
    "id": "doc2",
    "document": "Research excerpt",
    "metadata": {"source": "r", "doc_type": "research"},
    "distance": 0.2,
    "score": 0.85,
}


def test_opponent_run_appends_history() -> None:
    gemini = MagicMock()
    gemini.generate = MagicMock(return_value="Structured opponent reply.")

    agent = OpponentAgent(gemini_client=gemini, project_root=get_project_root())
    state = {
        "debate_topic": "Should AI be regulated?",
        "position": "pro",
        "conversation_history": [
            {"turn": 0, "agent": "proponent", "argument": "prior", "citations": []},
        ],
        "current_turn": 1,
        "max_turns": 4,
        "search_queries_used": [],
        "evidence_cited": [],
        "debate_status": "ongoing",
        "error_log": [],
    }

    with patch("src.agents.opponent.query_vector_db", return_value=[_HIT]):
        out = agent.run(state)

    assert out["conversation_history"][-1]["agent"] == "opponent"
    gemini.generate.assert_called_once()

