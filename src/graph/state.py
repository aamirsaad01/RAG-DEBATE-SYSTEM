"""Shared LangGraph state schema (SCOPE_DOCUMENT §3.2)."""

from __future__ import annotations

from typing import Any

from typing_extensions import NotRequired, TypedDict


class DebateState(TypedDict):
    """Central debate state persisted across LangGraph nodes and checkpoints."""

    debate_topic: str
    position: str
    conversation_history: list[dict[str, Any]]
    current_turn: int
    max_turns: int
    search_queries_used: list[dict[str, Any]]
    evidence_cited: list[dict[str, Any]]
    debate_status: str
    error_log: list[str]
    adjudicator_verdict: NotRequired[dict[str, Any] | None]
    adjudicator_provider: NotRequired[str]
