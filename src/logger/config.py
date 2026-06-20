"""Centralized logging setup driven by ``config/logging_config.yaml``."""

from __future__ import annotations

import logging.config
from pathlib import Path
from typing import Any

from ..config.loader import load_yaml_config


def _ensure_log_directory(handler_cfg: dict[str, Any], project_root: Path) -> None:
    filename = handler_cfg.get("filename")
    if isinstance(filename, str) and not Path(filename).is_absolute():
        full = project_root / filename
        full.parent.mkdir(parents=True, exist_ok=True)
        handler_cfg["filename"] = str(full.resolve())


def setup_logging(
    *,
    project_root: Path | None = None,
    config_relative_path: str = "config/logging_config.yaml",
) -> None:
    """Configure the root logger using dictConfig from YAML."""
    root = project_root or Path(__file__).resolve().parents[2]
    cfg_path = root / config_relative_path
    cfg: dict[str, Any] = load_yaml_config(cfg_path)

    handlers = cfg.get("handlers") or {}
    for handler in handlers.values():
        if isinstance(handler, dict) and handler.get("filename") is not None:
            _ensure_log_directory(handler, root)

    logging.config.dictConfig(cfg)
