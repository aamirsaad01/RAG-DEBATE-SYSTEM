"""Adjudicator agent with LLM output mocked."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from src.agents.adjudicator import AdjudicatorAgent
from src.config.settings import get_project_root

_DIMS = (
    "logical_coherence",
    "evidence_quality",
    "persuasiveness",
    "counter_argument_engagement",
    "rag_utilization",
)

_VERDICT_RAW = {
    "winner": "proponent",
    "scores": {
        "proponent": {d: 8 for d in _DIMS},
        "opponent": {d: 5 for d in _DIMS},
    },
    "rationale": "Proponent was clearer.",
}


def test_adjudicator_parses_json_from_groq() -> None:
    groq = MagicMock()
    groq.generate = MagicMock(
        return_value=json.dumps(_VERDICT_RAW),
    )
    state = {
        "debate_topic": "t",
        "position": "pro",
        "conversation_history": [
            {"turn": 0, "agent": "proponent", "argument": "a1", "citations": []},
        ],
        "current_turn": 1,
        "max_turns": 2,
        "search_queries_used": [],
        "evidence_cited": [],
        "debate_status": "ongoing",
        "error_log": [],
        "adjudicator_provider": "groq",
    }
    agent = AdjudicatorAgent(groq_client=groq, project_root=get_project_root())
    out = agent.run(state)
    assert out.get("debate_status") == "completed"
    verdict = out.get("adjudicator_verdict") or {}
    assert verdict.get("winner") == "proponent"
