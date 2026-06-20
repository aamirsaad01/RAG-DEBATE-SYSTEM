"""LangGraph node wrappers around validators, agents, and error handling."""

from __future__ import annotations

from typing import Any, cast

from src.agents.adjudicator import AdjudicatorAgent
from src.agents.base import build_rag_query, debate_config
from src.agents.opponent import OpponentAgent
from src.agents.proponent import ProponentAgent
from src.config.settings import get_project_root
from src.graph.state import DebateState


def _as_dict(state: DebateState) -> dict[str, Any]:
    return dict(state)


def input_validator_node(state: DebateState) -> DebateState:
    """Sanitize topic, clamp ``max_turns``, initialize collections, default ``position``."""
    root = get_project_root()
    dcfg = debate_config(root)
    default_max = int(dcfg.get("default_max_turns", 6))
    min_m = int(dcfg.get("min_max_turns", 3))
    max_m = int(dcfg.get("max_max_turns", 10))

    topic = (state.get("debate_topic") or "").strip()
    if not topic:
        out: dict[str, Any] = {
            "debate_topic": "",
            "position": str(state.get("position") or "pro"),
            "conversation_history": list(state.get("conversation_history") or []),
            "current_turn": int(state.get("current_turn", 0)),
            "max_turns": int(state.get("max_turns") or default_max),
            "search_queries_used": list(state.get("search_queries_used") or []),
            "evidence_cited": list(state.get("evidence_cited") or []),
            "debate_status": "error",
            "error_log": list(state.get("error_log") or []) + ["input_validator: debate_topic is empty"],
        }
        if state.get("adjudicator_verdict") is not None:
            out["adjudicator_verdict"] = state["adjudicator_verdict"]
        if state.get("adjudicator_provider"):
            out["adjudicator_provider"] = state["adjudicator_provider"]
        return cast(DebateState, out)

    mt = int(state.get("max_turns") or default_max)
    mt = max(min_m, min(max_m, mt))

    pos = str(state.get("position") or "pro").lower()
    if pos not in {"pro", "con"}:
        pos = "pro"

    out2: dict[str, Any] = {
        "debate_topic": topic,
        "position": pos,
        "conversation_history": list(state.get("conversation_history") or []),
        "current_turn": int(state.get("current_turn", 0)),
        "max_turns": mt,
        "search_queries_used": list(state.get("search_queries_used") or []),
        "evidence_cited": list(state.get("evidence_cited") or []),
        "debate_status": str(state.get("debate_status") or "ongoing"),
        "error_log": list(state.get("error_log") or []),
        "adjudicator_verdict": state.get("adjudicator_verdict"),
    }
    if state.get("adjudicator_provider"):
        out2["adjudicator_provider"] = state["adjudicator_provider"]
    return cast(DebateState, out2)


def route_turn_node(state: DebateState) -> DebateState:
    """Passthrough hub before conditional routing (proponent/opponent/adjudicator/error)."""
    return state


def proponent_node(state: DebateState) -> DebateState:
    agent = ProponentAgent(project_root=get_project_root())
    base = _as_dict(state)
    query = build_rag_query(base)
    out = agent.run(base)
    merged_sq = list(state.get("search_queries_used") or [])
    merged_sq.append(
        {
            "agent": "proponent",
            "turn": int(state.get("current_turn", 0)),
            "query": query,
        },
    )
    out["search_queries_used"] = merged_sq
    return cast(DebateState, out)


def opponent_node(state: DebateState) -> DebateState:
    agent = OpponentAgent(project_root=get_project_root())
    base = _as_dict(state)
    query = build_rag_query(base)
    out = agent.run(base)
    merged_sq = list(state.get("search_queries_used") or [])
    merged_sq.append(
        {
            "agent": "opponent",
            "turn": int(state.get("current_turn", 0)),
            "query": query,
        },
    )
    out["search_queries_used"] = merged_sq
    return cast(DebateState, out)


def adjudicator_node(state: DebateState) -> DebateState:
    agent = AdjudicatorAgent(project_root=get_project_root())
    out = agent.run(_as_dict(state))
    return cast(DebateState, out)


def error_recovery_node(state: DebateState) -> DebateState:
    """Terminal normalization when the graph aborts due to ``debate_status == \"error\"``."""
    err_log = list(state.get("error_log") or [])
    tag = "error_recovery_node: debate flagged before speaking turns completed"
    if not err_log or err_log[-1] != tag:
        err_log = err_log + [tag]
    out: dict[str, Any] = {
        "debate_topic": str(state.get("debate_topic") or ""),
        "position": str(state.get("position") or "pro"),
        "conversation_history": list(state.get("conversation_history") or []),
        "current_turn": int(state.get("current_turn", 0)),
        "max_turns": int(state.get("max_turns", 0)),
        "search_queries_used": list(state.get("search_queries_used") or []),
        "evidence_cited": list(state.get("evidence_cited") or []),
        "debate_status": "error",
        "error_log": err_log,
        "adjudicator_verdict": state.get("adjudicator_verdict"),
    }
    if state.get("adjudicator_provider"):
        out["adjudicator_provider"] = state["adjudicator_provider"]
    return cast(DebateState, out)
