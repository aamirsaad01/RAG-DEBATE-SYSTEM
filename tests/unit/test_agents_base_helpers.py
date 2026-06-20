"""Pure helpers in ``src.agents.base``."""

from __future__ import annotations

from src.agents.base import (
    build_rag_query,
    debate_config,
    filter_hits_by_score,
    format_evidence_block,
    format_few_shots_block,
    hits_to_evidence_records,
)


def test_build_rag_query_includes_topic_and_history() -> None:
    q = build_rag_query(
        {
            "debate_topic": "AI safety",
            "conversation_history": [{"agent": "proponent", "argument": "hello world"}],
        },
    )
    assert "AI safety" in q
    assert "proponent:" in q


def test_filter_hits_by_score() -> None:
    hits = [{"score": 0.5}, {"score": 0.9}]
    assert len(filter_hits_by_score(hits, 0.6)) == 1


def test_format_evidence_block_empty() -> None:
    assert "No relevant passages" in format_evidence_block([])


def test_hits_to_evidence_records_shape() -> None:
    out = hits_to_evidence_records(
        [{"id": "x", "document": "body", "metadata": {"source": "s"}, "score": 0.8}],
        agent="proponent",
        turn=1,
    )
    assert out[0]["cited_by_agent"] == "proponent"
    assert out[0]["turn"] == 1


def test_format_few_shots_block_empty() -> None:
    assert format_few_shots_block([]) == ""


def test_debate_config_loads_yaml() -> None:
    cfg = debate_config()
    assert isinstance(cfg, dict)
    assert "default_max_turns" in cfg or "evidence_retrieval" in cfg or cfg
