"""``src.agents.error_recovery``."""

from __future__ import annotations

from src.agents.error_recovery import adjudicator_error_verdict, apply_agent_fallback


def test_apply_agent_fallback_appends_placeholder() -> None:
    state = {
        "debate_topic": "t",
        "position": "pro",
        "conversation_history": [],
        "current_turn": 0,
        "max_turns": 4,
        "search_queries_used": [],
        "evidence_cited": [],
        "debate_status": "ongoing",
        "error_log": [],
    }
    out = apply_agent_fallback(state, "proponent", RuntimeError("boom"))
    assert out["current_turn"] == 1
    assert out["conversation_history"][-1].get("fallback") is True


def test_adjudicator_error_verdict_shape() -> None:
    v = adjudicator_error_verdict(ValueError("x"))
    assert v.get("error") is True
    assert "scores" in v
