"""Conditional routing for the debate turn loop."""

from __future__ import annotations

from typing import Literal

from src.graph.state import DebateState

RouteTarget = Literal["error_recovery", "adjudicator", "proponent", "opponent"]


def route_turn(state: DebateState) -> RouteTarget:
    """
    Router policy:
    - ``debate_status == "error"`` → ``error_recovery`` → END
    - ``current_turn >= max_turns`` → ``adjudicator``
    - even ``current_turn`` → ``proponent``
    - odd ``current_turn`` → ``opponent``
    """
    if state.get("debate_status") == "error":
        return "error_recovery"
    max_turns = int(state.get("max_turns", 0))
    current = int(state.get("current_turn", 0))
    if current >= max_turns:
        return "adjudicator"
    if current % 2 == 0:
        return "proponent"
    return "opponent"
