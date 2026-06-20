"""Load YAML configuration files with `${ENV_VAR}` substitution."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

_ENV_PATTERN = re.compile(r"\$\{([^}]+)\}")


def _substitute_env(value: Any) -> Any:
    if isinstance(value, str):

        def repl(match: re.Match[str]) -> str:
            key = match.group(1).strip()
            if key == "HOME":
                return str(Path.home())
            return os.environ.get(key, "")

        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, dict):
        return {k: _substitute_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute_env(v) for v in value]
    return value


def load_yaml_config(path: Path | str) -> dict[str, Any]:
    """Parse a YAML file and expand `${VAR}` placeholders (and `${HOME}`)."""
    file_path = Path(path)
    raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        msg = f"Expected mapping at root of {file_path}"
        raise TypeError(msg)
    return _substitute_env(raw)  # type: ignore[return-value]


def load_project_yaml(relative_path: str, project_root: Path | None = None) -> dict[str, Any]:
    """Load YAML relative to the project root (e.g. ``config/api_config.yaml``)."""
    root = project_root or Path(__file__).resolve().parents[2]
    return load_yaml_config(root / relative_path)
