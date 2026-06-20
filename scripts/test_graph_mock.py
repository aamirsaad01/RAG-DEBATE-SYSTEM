#!/usr/bin/env python3
"""
Run the debate graph with mocked agents (no Groq/Gemini/Chroma calls).

Usage (from repo root):
    python scripts/test_graph_mock.py

Requires PYTHONPATH to include the project root (or run from root with ``set PYTHONPATH=.``).
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from pprint import pprint
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.graph.graph import compile_debate_app  # noqa: E402


class FakeProponent:
    """Returns dummy state after a \"proponent\" turn (no API)."""

    _seq = 0

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def run(self, state: dict) -> dict:
        FakeProponent._seq += 1
        out = copy.deepcopy(dict(state))
        t = int(out.get("current_turn", 0))
        hist = list(out.get("conversation_history") or [])
        hist.append(
            {
                "turn": t,
                "agent": "proponent",
                "argument": f"[MOCK] Proponent argument #{FakeProponent._seq}",
                "citations": [{"doc_id": "mock_policy_001", "excerpt": "Synthetic evidence."}],
            },
        )
        out["conversation_history"] = hist
        out["current_turn"] = t + 1
        return out


class FakeOpponent:
    _seq = 0

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def run(self, state: dict) -> dict:
        FakeOpponent._seq += 1
        out = copy.deepcopy(dict(state))
        t = int(out.get("current_turn", 0))
        hist = list(out.get("conversation_history") or [])
        hist.append(
            {
                "turn": t,
                "agent": "opponent",
                "argument": f"[MOCK] Opponent rebuttal #{FakeOpponent._seq}",
                "citations": [{"doc_id": "mock_research_002", "excerpt": "Synthetic counter-evidence."}],
            },
        )
        out["conversation_history"] = hist
        out["current_turn"] = t + 1
        return out


_DIMS = (
    "logical_coherence",
    "evidence_quality",
    "persuasiveness",
    "counter_argument_engagement",
    "rag_utilization",
)


class FakeAdjudicator:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def run(self, state: dict) -> dict:
        out = copy.deepcopy(dict(state))
        verdict = {
            "winner": "tie",
            "scores": {
                "proponent": {d: 7 for d in _DIMS},
                "opponent": {d: 7 for d in _DIMS},
            },
            "rationale": "[MOCK] Neutral evaluation complete.",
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


def main() -> None:
    patches = (
        patch("src.graph.nodes.ProponentAgent", FakeProponent),
        patch("src.graph.nodes.OpponentAgent", FakeOpponent),
        patch("src.graph.nodes.AdjudicatorAgent", FakeAdjudicator),
    )
    for p in patches:
        p.start()

    try:
        app = compile_debate_app()
        initial = {
            "debate_topic": "Should AI be regulated?",
            "position": "pro",
            "conversation_history": [],
            "current_turn": 0,
            "max_turns": 6,
            "search_queries_used": [],
            "evidence_cited": [],
            "debate_status": "ongoing",
            "error_log": [],
        }
        cfg = {"configurable": {"thread_id": "mock-debate-test"}}

        print("=== Mock debate: max_turns=6 (six speech turns: P,O,P,O,P,O then adjudicator) ===\n")

        transition = 0
        last_snap: dict | None = None
        # Single run: stream full state after each super-step (no second graph execution).
        for snap in app.stream(initial, cfg, stream_mode="values"):
            transition += 1
            last_snap = snap if isinstance(snap, dict) else dict(snap)
            print(f"--- transition {transition} ---")
            slim = {
                "debate_topic": last_snap.get("debate_topic"),
                "current_turn": last_snap.get("current_turn"),
                "max_turns": last_snap.get("max_turns"),
                "debate_status": last_snap.get("debate_status"),
                "history_len": len(last_snap.get("conversation_history") or []),
                "last_speaker": (last_snap.get("conversation_history") or [{}])[-1].get("agent")
                if last_snap.get("conversation_history")
                else None,
                "last_argument_preview": str((last_snap.get("conversation_history") or [{}])[-1].get("argument", ""))[:120],
                "search_queries_used_count": len(last_snap.get("search_queries_used") or []),
                "error_log_tail": (last_snap.get("error_log") or [])[-2:],
            }
            pprint(slim, width=120)
            if last_snap.get("adjudicator_verdict"):
                print("  adjudicator_verdict (truncated):")
                print(json.dumps(last_snap["adjudicator_verdict"], indent=2)[:700])

        print("\n=== Summary ===")
        if last_snap:
            print(f"debate_status={last_snap.get('debate_status')!r} current_turn={last_snap.get('current_turn')}")
            print(f"messages in conversation_history: {len(last_snap.get('conversation_history') or [])}")

    finally:
        for p in reversed(patches):
            p.stop()


if __name__ == "__main__":
    main()
