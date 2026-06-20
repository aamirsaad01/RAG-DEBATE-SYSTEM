"""Base agent contract and shared debate helpers."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from src.config.loader import load_project_yaml
from src.config.settings import get_project_root


class BaseAgent(ABC):
    """All debate agents implement a state-in / state-out step."""

    @abstractmethod
    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return a new state dict after this agent's turn."""
        ...


def clone_state(state: dict[str, Any]) -> dict[str, Any]:
    """Deep copy to avoid accidental shared mutations."""
    return copy.deepcopy(state)


def debate_config(project_root: Path | None = None) -> dict[str, Any]:
    return load_project_yaml("config/debate_config.yaml", project_root=project_root or get_project_root())


def build_rag_query(state: dict[str, Any], *, tail_turns: int = 8) -> str:
    """Compose a retrieval query from the topic + recent transcript."""
    topic = (state.get("debate_topic") or state.get("topic") or "").strip()
    lines = [f"Debate topic: {topic}"]
    hist = state.get("conversation_history") or []
    if isinstance(hist, list):
        for msg in hist[-tail_turns:]:
            if not isinstance(msg, dict):
                continue
            agent = msg.get("agent") or msg.get("role") or "speaker"
            body = msg.get("argument") or msg.get("content") or ""
            lines.append(f"{agent}: {str(body)[:1200]}")
    return "\n".join(lines).strip()


def filter_hits_by_score(hits: list[dict[str, Any]], min_score: float) -> list[dict[str, Any]]:
    return [h for h in hits if float(h.get("score") or 0.0) >= min_score]


def format_evidence_block(hits: list[dict[str, Any]], *, max_chars_per_chunk: int = 900) -> str:
    """Turn retrieval hits into a single prompt-friendly evidence section."""
    if not hits:
        return "(No relevant passages retrieved.)"
    blocks: list[str] = []
    for i, h in enumerate(hits, start=1):
        meta = h.get("metadata") or {}
        doc_ref = meta.get("source") or h.get("id") or f"chunk_{i}"
        doc_type = meta.get("doc_type", "")
        text = str(h.get("document") or "")[:max_chars_per_chunk]
        raw_score = h.get("score")
        score_s = f"{float(raw_score):.4f}" if raw_score is not None else "n/a"
        blocks.append(
            f"[{i}] doc_id={h.get('id')} source={doc_ref} type={doc_type} score={score_s}\n{text}",
        )
    return "\n\n".join(blocks)


def hits_to_evidence_records(
    hits: list[dict[str, Any]],
    *,
    agent: str,
    turn: int,
) -> list[dict[str, Any]]:
    """Normalize retrieval hits for ``state['evidence_cited']``."""
    out: list[dict[str, Any]] = []
    for h in hits:
        meta = dict(h.get("metadata") or {})
        src = str(meta.get("source") or "")
        did = str(h.get("id") or meta.get("chunk_id") or "")
        excerpt = str(h.get("document") or "")[:400]
        out.append(
            {
                "doc_id": did,
                "source": src,
                "doc_type": meta.get("doc_type"),
                "score": float(h.get("score") or 0.0),
                "turn": turn,
                "cited_by_agent": agent,
                "excerpt": excerpt,
            },
        )
    return out


def format_few_shots_block(shots: list[dict[str, Any]]) -> str:
    """Serialize few-shot dicts as readable prompt context."""
    if not shots:
        return ""
    import json

    return "Few-shot examples (style reference):\n" + json.dumps(shots, indent=2, ensure_ascii=False)
