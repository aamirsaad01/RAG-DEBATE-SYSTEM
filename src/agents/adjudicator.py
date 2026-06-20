"""Adjudicator agent — rubric-grounded JSON verdict via Groq or Gemini."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.agents.base import BaseAgent, clone_state
from src.agents.error_recovery import adjudicator_error_verdict
from src.api_clients.config_loader import load_api_config
from src.api_clients.gemini_client import GeminiClient
from src.api_clients.groq_client import GroqClient
from src.config.settings import get_project_root
from src.tools.prompts import load_adjudicator_rubric, load_system_prompt, load_task_instructions


def _strip_code_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
        t = re.sub(r"\s*```$", "", t)
    return t.strip()


def _parse_verdict_json(text: str) -> dict[str, Any]:
    payload = _strip_code_fence(text)
    return json.loads(payload)


class AdjudicatorAgent(BaseAgent):
    """
    Reads ``conversation_history``, loads rubric + persona, calls an LLM for structured scores.

    ``state`` may set ``adjudicator_provider`` to ``\"groq\"`` or ``\"gemini\"`` (default ``groq``).
    """

    def __init__(
        self,
        *,
        provider: str | None = None,
        groq_client: GroqClient | None = None,
        gemini_client: GeminiClient | None = None,
        project_root: Path | None = None,
    ) -> None:
        self._root = project_root or get_project_root()
        self._default_provider = (provider or "groq").strip().lower()
        self._groq = groq_client
        self._gemini = gemini_client

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        rubric = load_adjudicator_rubric(project_root=self._root)
        system_base = load_system_prompt("adjudicator", project_root=self._root)
        instructions = load_task_instructions("adjudicator", project_root=self._root)
        cfg = load_api_config()

        provider = (state.get("adjudicator_provider") or self._default_provider or "groq").strip().lower()
        if provider not in {"groq", "gemini"}:
            provider = "groq"

        dim_ids = [d["id"] for d in rubric.get("dimensions", []) if isinstance(d, dict) and "id" in d]
        schema_hint = {
            "scores": {
                "proponent": {dim: "0-10 integer for each id" for dim in dim_ids},
                "opponent": {dim: "0-10 integer for each id" for dim in dim_ids},
            },
            "winner": "proponent|opponent|tie",
            "rationale": "short explanation grounded in the rubric",
        }

        system = "\n\n".join(
            [
                system_base,
                "Evaluation rubric (JSON):",
                json.dumps(rubric, indent=2, ensure_ascii=False),
                "You must respond with ONLY valid JSON (no markdown fences). Use exactly these dimension ids as keys:",
                ", ".join(dim_ids),
            ],
        )

        user = "\n\n".join(
            [
                instructions,
                "Full conversation_history:",
                json.dumps(state.get("conversation_history") or [], indent=2, ensure_ascii=False),
                "Required output schema (shape):",
                json.dumps(schema_hint, indent=2, ensure_ascii=False),
            ],
        )

        try:
            if provider == "gemini":
                client = self._gemini or GeminiClient()
                model = cfg["gemini"]["model"]
                raw = client.generate(system, user, model)
            else:
                client = self._groq or GroqClient()
                model = cfg["groq"]["model"]
                raw = client.generate(system, user, model)

            verdict = _parse_verdict_json(raw)
        except Exception as exc:
            new_state = clone_state(state)
            log = new_state.setdefault("error_log", [])
            if isinstance(log, list):
                log.append(f"[adjudicator] {exc}")
            new_state["adjudicator_verdict"] = adjudicator_error_verdict(exc)
            new_state["debate_status"] = "error"
            return new_state

        new_state = clone_state(state)
        new_state["adjudicator_verdict"] = verdict
        new_state["debate_status"] = "completed"

        hist = new_state.setdefault("conversation_history", [])
        if isinstance(hist, list):
            hist.append(
                {
                    "turn": int(new_state.get("current_turn", 0)),
                    "agent": "adjudicator",
                    "argument": str(verdict.get("rationale", "")),
                    "verdict": verdict,
                },
            )

        return new_state
