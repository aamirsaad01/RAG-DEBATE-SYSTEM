"""Tests for :class:`src.graph.state.DebateState` shape (TypedDict keys)."""

from __future__ import annotations

import typing
from typing import cast

import pytest

from src.graph.state import DebateState


def _required_keys(tp: type) -> set[str]:
    hints = typing.get_type_hints(tp, include_extras=True)
    required: set[str] = set()
    for name, hint in hints.items():
        origin = getattr(hint, "__origin__", None)
        args = getattr(hint, "__args__", ())
        from typing_extensions import NotRequired  # noqa: PLC0415

        if origin is NotRequired or any(getattr(a, "__origin__", None) is NotRequired for a in args):
            continue
        required.add(name)
    return required


def test_debate_state_required_keys_present() -> None:
    """Every required DebateState key must exist on a valid snapshot."""
    req = _required_keys(DebateState)
    sample = cast(
        DebateState,
        {
            "debate_topic": "t",
            "position": "pro",
            "conversation_history": [],
            "current_turn": 0,
            "max_turns": 4,
            "search_queries_used": [],
            "evidence_cited": [],
            "debate_status": "ongoing",
            "error_log": [],
        },
    )
    missing = req - set(sample.keys())
    assert not missing, f"missing keys: {missing}"


@pytest.mark.parametrize(
    "bad_key",
    [
        "debate_topic",
        "position",
        "conversation_history",
        "current_turn",
        "max_turns",
        "search_queries_used",
        "evidence_cited",
        "debate_status",
        "error_log",
    ],
)
def test_debate_state_missing_required_key_fails_structure_check(bad_key: str) -> None:
    """Simulated runtime validation: reject dicts that omit a required field."""
    base: dict[str, object] = {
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
    del base[bad_key]
    req = _required_keys(DebateState)
    missing = req - set(base.keys())
    assert bad_key in missing
