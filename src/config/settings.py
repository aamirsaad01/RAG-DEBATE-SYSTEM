"""Environment-backed application settings loaded from `.env`."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application configuration sourced from environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(_PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    groq_api_key: str = ""
    google_api_key: str = ""
    environment: str = "development"


def get_project_root() -> Path:
    """Repository root (`rag-debate-system/`)."""
    return _PROJECT_ROOT


def get_settings() -> Settings:
    """Return cached settings instance (callers may wrap with lru_cache if desired)."""
    return Settings()
