"""Load ``config/api_config.yaml`` (cached)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from src.config.loader import load_project_yaml
from src.config.settings import get_project_root


@lru_cache(maxsize=1)
def load_api_config() -> dict[str, Any]:
    """Return merged API configuration from YAML (keys ``groq``, ``gemini``, ...)."""
    return load_project_yaml("config/api_config.yaml", project_root=get_project_root())


def clear_api_config_cache() -> None:
    """Invalidate cache (e.g. in tests after changing config files)."""
    load_api_config.cache_clear()
