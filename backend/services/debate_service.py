"""In-memory debate sessions and LangGraph execution."""

from __future__ import annotations

import logging
import uuid
from threading import Lock
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from src.graph.graph import build_debate_graph

logger = logging.getLogger(__name__)

_lock = Lock()
_sessions: dict[str, dict[str, Any]] = {}

_compiled_app = None


def get_compiled_app():
    """Single compiled graph + checkpointer (thread_id isolates debates)."""
    global _compiled_app
    if _compiled_app is None:
        checkpointer = MemorySaver()
        _compiled_app = build_debate_graph().compile(checkpointer=checkpointer)
    return _compiled_app


def _blank_state(topic: str, max_turns: int) -> dict[str, Any]:
    return {
        "debate_topic": topic.strip(),
        "position": "pro",
        "conversation_history": [],
        "current_turn": 0,
        "max_turns": max_turns,
        "search_queries_used": [],
        "evidence_cited": [],
        "debate_status": "ongoing",
        "error_log": [],
    }


def create_debate(topic: str, max_turns: int) -> str:
    """Allocate a debate id and store initial state; graph run starts separately."""
    debate_id = str(uuid.uuid4())
    initial = _blank_state(topic, max_turns)
    with _lock:
        _sessions[debate_id] = {
            "initial_state": initial,
            "final_state": None,
            "run_status": "pending",
            "error": None,
        }
    return debate_id


def run_debate_graph(debate_id: str) -> None:
    """Execute invoke synchronously (call from BackgroundTasks)."""
    try:
        with _lock:
            sess = _sessions.get(debate_id)
            if not sess:
                return
            sess["run_status"] = "running"
            initial = sess["initial_state"]
        app = get_compiled_app()
        cfg: dict[str, Any] = {"configurable": {"thread_id": debate_id}}
        final = app.invoke(initial, cfg)
        with _lock:
            s = _sessions.get(debate_id)
            if s:
                s["final_state"] = final
                if s.get("run_status") != "stopped":
                    s["run_status"] = "completed"
    except Exception as exc:
        logger.exception("Debate graph failed for %s", debate_id)
        with _lock:
            s = _sessions.get(debate_id)
            if s:
                s["run_status"] = "failed"
                s["error"] = str(exc)


def get_session(debate_id: str) -> dict[str, Any] | None:
    with _lock:
        return _sessions.get(debate_id)


def get_current_state(debate_id: str) -> dict[str, Any] | None:
    """Prefer final graph state when finished; otherwise initial snapshot."""
    sess = get_session(debate_id)
    if not sess:
        return None
    if sess.get("final_state"):
        return dict(sess["final_state"])
    return dict(sess["initial_state"])


def stop_debate(debate_id: str) -> dict[str, Any] | None:
    """Force ``debate_status`` to ``completed`` on stored state."""
    with _lock:
        sess = _sessions.get(debate_id)
        if not sess:
            return None
        target = sess.get("final_state") or sess.get("initial_state")
        st = dict(target or {})
        st["debate_status"] = "completed"
        sess["final_state"] = st
        sess["run_status"] = "stopped"
        return st


def session_meta(debate_id: str) -> dict[str, Any] | None:
    with _lock:
        s = _sessions.get(debate_id)
        if not s:
            return None
        return {
            "run_status": s.get("run_status"),
            "error": s.get("error"),
        }
