"""Load debate prompts from ``config/prompts/`` (``.txt`` system + ``.json`` few-shots)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config.settings import get_project_root

_VALID_AGENTS = frozenset({"proponent", "opponent", "adjudicator"})


def _normalize_agent(agent: str) -> str:
    key = agent.strip().lower()
    if key not in _VALID_AGENTS:
        msg = f"Unknown agent {agent!r}; expected one of {sorted(_VALID_AGENTS)}."
        raise ValueError(msg)
    return key


def _prompts_dir(project_root: Path | None) -> Path:
    root = project_root or get_project_root()
    return root / "config" / "prompts"


def load_system_prompt(agent: str, *, project_root: Path | None = None) -> str:
    """Return the system prompt text for ``proponent``, ``opponent``, or ``adjudicator``."""
    key = _normalize_agent(agent)
    path = _prompts_dir(project_root) / f"{key}_system.txt"
    if not path.is_file():
        msg = f"Missing system prompt file: {path}"
        raise FileNotFoundError(msg)
    return path.read_text(encoding="utf-8").strip()


def load_task_instructions(agent: str, *, project_root: Path | None = None) -> str:
    """Return optional task instructions from ``{agent}_instructions.txt`` (may be empty)."""
    key = _normalize_agent(agent)
    path = _prompts_dir(project_root) / f"{key}_instructions.txt"
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8").strip()


def load_adjudicator_rubric(*, project_root: Path | None = None) -> dict[str, Any]:
    """Load ``adjudicator_rubric.json`` (dimensions + scale)."""
    path = _prompts_dir(project_root) / "adjudicator_rubric.json"
    if not path.is_file():
        msg = f"Missing adjudicator rubric file: {path}"
        raise FileNotFoundError(msg)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = "adjudicator_rubric.json must contain a JSON object"
        raise TypeError(msg)
    return raw


def load_few_shots(agent: str, *, project_root: Path | None = None) -> list[dict[str, Any]]:
    """
    Load few-shot examples from ``{agent}_few_shot.json``.

    Returns the ``few_shots`` array (list of objects); empty list if absent or not a list.
    """
    key = _normalize_agent(agent)
    path = _prompts_dir(project_root) / f"{key}_few_shot.json"
    if not path.is_file():
        msg = f"Missing few-shot file: {path}"
        raise FileNotFoundError(msg)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return []
    shots = raw.get("few_shots")
    if not isinstance(shots, list):
        return []
    return [x for x in shots if isinstance(x, dict)]
