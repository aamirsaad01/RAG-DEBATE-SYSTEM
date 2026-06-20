"""Compile the debate LangGraph with checkpointing."""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.graph.edges import route_turn
from src.graph.nodes import (
    adjudicator_node,
    error_recovery_node,
    input_validator_node,
    opponent_node,
    proponent_node,
    route_turn_node,
)
from src.graph.state import DebateState


def build_debate_graph() -> StateGraph:
    """
    ``START → input_validator → route_turn → {proponent|opponent|adjudicator|error_recovery}``.

    ``proponent`` / ``opponent`` loop back to ``route_turn`` until ``current_turn >= max_turns``,
    then ``adjudicator → END``. ``error_recovery → END``.
    """
    g = StateGraph(DebateState)
    g.add_node("input_validator", input_validator_node)
    g.add_node("route_turn", route_turn_node)
    g.add_node("proponent", proponent_node)
    g.add_node("opponent", opponent_node)
    g.add_node("adjudicator", adjudicator_node)
    g.add_node("error_recovery", error_recovery_node)

    g.add_edge(START, "input_validator")
    g.add_edge("input_validator", "route_turn")

    g.add_conditional_edges(
        "route_turn",
        route_turn,
        {
            "error_recovery": "error_recovery",
            "adjudicator": "adjudicator",
            "proponent": "proponent",
            "opponent": "opponent",
        },
    )

    g.add_edge("proponent", "route_turn")
    g.add_edge("opponent", "route_turn")
    g.add_edge("adjudicator", END)
    g.add_edge("error_recovery", END)

    return g


# Short alias expected by docs / ``from src.graph.graph import build_graph``
build_graph = build_debate_graph


def compile_debate_app():
    """Return a compiled graph with in-memory checkpointing (:class:`MemorySaver`)."""
    checkpointer = MemorySaver()
    return build_debate_graph().compile(checkpointer=checkpointer)
