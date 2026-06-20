"""Fallback turns when an agent cannot complete after API retries."""

from __future__ import annotations

import traceback
from typing import Any

from src.agents.base import clone_state


def apply_agent_fallback(
    state: dict[str, Any],
    agent: str,
    error: BaseException,
    *,
    placeholder: str | None = None,
) -> dict[str, Any]:
    """
    Log the failure and append a placeholder message so the debate graph can continue.

    The placeholder turn is marked with ``fallback: True`` and a truncated error string.
    """
    new_state = clone_state(state)
    turn = int(new_state.get("current_turn", 0))
    msg = placeholder or (
        "This turn could not be generated because of an upstream API or retrieval error. "
        "The debate continues with this placeholder so downstream turns may proceed."
    )
    detail = str(error).strip() or error.__class__.__name__
    tb = traceback.format_exc()
    entry = {
        "turn": turn,
        "agent": agent,
        "argument": msg,
        "citations": [],
        "fallback": True,
        "error": detail[:800],
    }
    hist = new_state.setdefault("conversation_history", [])
    if isinstance(hist, list):
        hist.append(entry)

    log = new_state.setdefault("error_log", [])
    if isinstance(log, list):
        log.append(f"[{agent}] {detail[:2000]}")
        if tb and tb.strip() not in ("NoneType: None", ""):
            tail = tb.strip()
            max_tb = 1200
            if len(tail) > max_tb:
                tail = f"...[traceback truncated]\n{tail[-max_tb:]}"
            log.append(tail)

    new_state["current_turn"] = turn + 1
    return new_state


def adjudicator_error_verdict(error: BaseException) -> dict[str, Any]:
    """Minimal structured verdict when adjudication cannot call an LLM."""
    return {
        "error": True,
        "message": str(error)[:500],
        "winner": "tie",
        "scores": {
            "proponent": {},
            "opponent": {},
        },
        "rationale": "Adjudicator failed; debate marked incomplete.",
    }
