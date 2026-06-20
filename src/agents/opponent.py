"""Opponent agent — Gemini + RAG + skeptical persona."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.agents.base import (
    BaseAgent,
    build_rag_query,
    clone_state,
    debate_config,
    filter_hits_by_score,
    format_evidence_block,
    format_few_shots_block,
    hits_to_evidence_records,
)
from src.agents.error_recovery import apply_agent_fallback
from src.api_clients.config_loader import load_api_config
from src.api_clients.gemini_client import GeminiClient
from src.config.settings import get_project_root
from src.tools.prompts import load_few_shots, load_system_prompt, load_task_instructions
from src.vector_store.query_engine import query_vector_db


class OpponentAgent(BaseAgent):
    """Counter-advocate using Gemini and retrieval-backed critique."""

    def __init__(
        self,
        *,
        gemini_client: GeminiClient | None = None,
        project_root: Path | None = None,
    ) -> None:
        self._root = project_root or get_project_root()
        self._gemini = gemini_client or GeminiClient()

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        cfg_api = load_api_config()
        model = cfg_api["gemini"]["model"]
        dcfg = debate_config(self._root)
        er = dcfg.get("evidence_retrieval") or {}
        top_k = int(er.get("top_k_results", 5))
        min_score = float(er.get("min_similarity_score", 0.0))

        turn = int(state.get("current_turn", 0))

        try:
            query = build_rag_query(state)
            hits = query_vector_db(query, top_k, project_root=self._root)
            hits = filter_hits_by_score(hits, min_score)
            evidence_block = format_evidence_block(hits)

            system = load_system_prompt("opponent", project_root=self._root)
            few = load_few_shots("opponent", project_root=self._root)
            instructions = load_task_instructions("opponent", project_root=self._root)
            few_block = format_few_shots_block(few)

            topic = state.get("debate_topic") or state.get("topic") or ""
            transcript_hint = ""
            hist = state.get("conversation_history") or []
            if isinstance(hist, list) and hist:
                last = hist[-1]
                if isinstance(last, dict):
                    transcript_hint = str(last.get("argument") or "")[:2000]

            user_prompt = "\n\n".join(
                [
                    f"Debate topic: {topic}",
                    instructions,
                    "Latest proponent text to respond to:",
                    transcript_hint or "(no prior proponent text)",
                    "Retrieved evidence (cite doc_id values when used):",
                    evidence_block,
                    few_block,
                    "Write your opponent rebuttal following your system rules.",
                ],
            ).strip()

            reply = self._gemini.generate(system, user_prompt, model)
        except Exception as exc:
            return apply_agent_fallback(state, "opponent", exc)

        new_state = clone_state(state)
        citations_out = hits_to_evidence_records(hits, agent="opponent", turn=turn)
        hist = new_state.setdefault("conversation_history", [])
        if isinstance(hist, list):
            hist.append(
                {
                    "turn": turn,
                    "agent": "opponent",
                    "argument": reply.strip(),
                    "citations": citations_out,
                },
            )

        ev = new_state.setdefault("evidence_cited", [])
        if isinstance(ev, list):
            ev.extend(citations_out)

        new_state["current_turn"] = turn + 1
        return new_state
