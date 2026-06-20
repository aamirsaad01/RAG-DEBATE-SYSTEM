"""``src.logger.config.setup_logging``."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from src.logger.config import setup_logging


@pytest.fixture(autouse=True)
def reset_logging() -> None:
    yield
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.setLevel(logging.WARNING)


def test_setup_logging_with_project_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    yaml_text = """
version: 1
disable_existing_loggers: false
root:
  level: INFO
  handlers: [console]
handlers:
  console:
    class: logging.StreamHandler
    level: INFO
    stream: ext://sys.stdout
formatters:
  simple:
    format: "%(message)s"
"""
    (cfg_dir / "logging_config.yaml").write_text(yaml_text.strip(), encoding="utf-8")

    setup_logging(project_root=tmp_path, config_relative_path="config/logging_config.yaml")
    logging.getLogger("test_logger_cfg").info("ok")
