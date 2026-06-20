"""Exercise ``src.tools.prompts`` against the repo ``config/prompts`` tree."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.tools.prompts import (
    load_adjudicator_rubric,
    load_few_shots,
    load_system_prompt,
    load_task_instructions,
)


def test_load_system_prompt_all_agents() -> None:
    for agent in ("proponent", "opponent", "adjudicator"):
        text = load_system_prompt(agent)
        assert isinstance(text, str) and len(text) > 10


def test_normalize_unknown_agent_raises() -> None:
    with pytest.raises(ValueError, match="Unknown agent"):
        load_system_prompt("not_an_agent")


def test_load_task_instructions_returns_string() -> None:
    ins = load_task_instructions("proponent")
    assert isinstance(ins, str)


def test_load_adjudicator_rubric_is_dict() -> None:
    rubric = load_adjudicator_rubric()
    assert isinstance(rubric, dict)
    assert "dimensions" in rubric


def test_load_few_shots_returns_list_of_dicts() -> None:
    shots = load_few_shots("proponent")
    assert isinstance(shots, list)
    assert all(isinstance(x, dict) for x in shots)


def test_load_adjudicator_rubric_bad_json_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prompts_dir = tmp_path / "config" / "prompts"
    prompts_dir.mkdir(parents=True)
    bad = prompts_dir / "adjudicator_rubric.json"
    bad.write_text("[1,2,3]", encoding="utf-8")

    monkeypatch.setattr("src.tools.prompts._prompts_dir", lambda _root=None: prompts_dir)

    with pytest.raises(TypeError, match="JSON object"):
        load_adjudicator_rubric(project_root=tmp_path)


def test_load_few_shots_non_dict_json_returns_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prompts_dir = tmp_path / "config" / "prompts"
    prompts_dir.mkdir(parents=True)
    (prompts_dir / "proponent_few_shot.json").write_text("[1,2]", encoding="utf-8")
    monkeypatch.setattr("src.tools.prompts._prompts_dir", lambda _root=None: prompts_dir)

    assert load_few_shots("proponent", project_root=tmp_path) == []
