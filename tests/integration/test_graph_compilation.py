"""LangGraph structure: compile step and registered node names."""

from __future__ import annotations

from src.graph.graph import build_debate_graph, compile_debate_app


def test_build_debate_graph_has_expected_nodes() -> None:
    g = build_debate_graph()
    names = set(g.nodes.keys())
    assert names == {
        "input_validator",
        "route_turn",
        "proponent",
        "opponent",
        "adjudicator",
        "error_recovery",
    }


def test_compile_debate_app_produces_runnable_with_checkpointer() -> None:
    app = compile_debate_app()
    assert hasattr(app, "invoke")
    assert callable(app.invoke)
