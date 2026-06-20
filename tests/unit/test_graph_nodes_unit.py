"""Focused ``src.graph.nodes`` branches."""

from __future__ import annotations

from typing import cast

from src.graph.nodes import input_validator_node
from src.graph.state import DebateState


def test_input_validator_empty_topic_sets_error() -> None:
    state = cast(
        DebateState,
        {
            "debate_topic": "",
            "position": "pro",
            "conversation_history": [],
            "current_turn": 0,
            "max_turns": 6,
            "search_queries_used": [],
            "evidence_cited": [],
            "debate_status": "ongoing",
            "error_log": [],
        },
    )
    out = input_validator_node(state)
    assert out["debate_status"] == "error"
    assert any("debate_topic is empty" in x for x in out["error_log"])
