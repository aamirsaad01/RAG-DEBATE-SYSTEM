"""End-to-end debate run with graph agents mocked (no external APIs)."""

from __future__ import annotations

import copy
from unittest.mock import patch

import pytest

from src.graph.graph import compile_debate_app

_DIMS = (
    "logical_coherence",
    "evidence_quality",
    "persuasiveness",
    "counter_argument_engagement",
    "rag_utilization",
)


class _FakeProponent:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def run(self, state: dict) -> dict:
        out = copy.deepcopy(dict(state))
        t = int(out.get("current_turn", 0))
        hist = list(out.get("conversation_history") or [])
        hist.append(
            {
                "turn": t,
                "agent": "proponent",
                "argument": f"[FAKE] Proponent at turn {t}",
                "citations": [],
            },
        )
        out["conversation_history"] = hist
        out["current_turn"] = t + 1
        return out


class _FakeOpponent:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def run(self, state: dict) -> dict:
        out = copy.deepcopy(dict(state))
        t = int(out.get("current_turn", 0))
        hist = list(out.get("conversation_history") or [])
        hist.append(
            {
                "turn": t,
                "agent": "opponent",
                "argument": f"[FAKE] Opponent at turn {t}",
                "citations": [],
            },
        )
        out["conversation_history"] = hist
        out["current_turn"] = t + 1
        return out


class _FakeAdjudicator:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def run(self, state: dict) -> dict:
        out = copy.deepcopy(dict(state))
        verdict = {
            "winner": "tie",
            "scores": {
                "proponent": {d: 7 for d in _DIMS},
                "opponent": {d: 6 for d in _DIMS},
            },
            "rationale": "[FAKE] Rubric-grounded verdict.",
        }
        out["adjudicator_verdict"] = verdict
        out["debate_status"] = "completed"
        hist = list(out.get("conversation_history") or [])
        hist.append(
            {
                "turn": int(out.get("current_turn", 0)),
                "agent": "adjudicator",
                "argument": verdict["rationale"],
                "verdict": verdict,
            },
        )
        out["conversation_history"] = hist
        return out


@pytest.fixture
def mock_debate_stack() -> None:
    stub_hit = [
        {
            "id": "stub",
            "document": "stub doc",
            "metadata": {},
            "distance": 0.1,
            "score": 0.9,
        },
    ]
    patchers = (
        patch("src.graph.nodes.ProponentAgent", _FakeProponent),
        patch("src.graph.nodes.OpponentAgent", _FakeOpponent),
        patch("src.graph.nodes.AdjudicatorAgent", _FakeAdjudicator),
        patch("src.agents.proponent.query_vector_db", return_value=stub_hit),
        patch("src.agents.opponent.query_vector_db", return_value=stub_hit),
    )
    for p in patchers:
        p.start()
    yield
    for p in reversed(patchers):
        p.stop()


def test_four_turn_debate_produces_four_speeches_and_five_adjudicator_scores(mock_debate_stack: None) -> None:
    """``max_turns=4`` yields four proponent/opponent messages; verdict uses five rubric dimensions."""
    app = compile_debate_app()
    initial = {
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
    cfg = {"configurable": {"thread_id": "pytest-debate-flow"}}

    final = app.invoke(initial, cfg)

    hist = final.get("conversation_history") or []
    debate_msgs = [h for h in hist if h.get("agent") in ("proponent", "opponent")]
    assert len(debate_msgs) == 4

    verdict = final.get("adjudicator_verdict") or {}
    scores = verdict.get("scores") or {}
    pro_scores = scores.get("proponent") or {}
    assert len(pro_scores) == 5
    assert set(pro_scores.keys()) == set(_DIMS)
