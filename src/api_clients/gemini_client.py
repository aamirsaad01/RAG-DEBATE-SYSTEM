"""Google Generative AI (Gemini) client with backoff and RPM monitoring."""

from __future__ import annotations

from typing import Any

import google.generativeai as genai
from google.api_core import exceptions as google_exceptions

from src.api_clients.api_monitor import APIMonitor
from src.api_clients.base_client import BaseAPIClient
from src.api_clients.config_loader import load_api_config
from src.api_clients.exceptions import APIAuthError, APIClientError, APITimeoutError, RateLimitError
from src.config.settings import get_settings


def _gemini_cfg() -> dict[str, Any]:
    return load_api_config()["gemini"]


class GeminiClient(BaseAPIClient):
    """Gemini ``GenerativeModel`` wrapper with proactive RPM limits and retries."""

    def __init__(self, *, api_key: str | None = None, config: dict[str, Any] | None = None) -> None:
        cfg = config or _gemini_cfg()
        settings = get_settings()
        key = (api_key or (cfg.get("api_key") or "").strip() or settings.google_api_key).strip()
        if not key:
            msg = "Google API key missing: set GOOGLE_API_KEY or config/api_config.yaml gemini.api_key"
            raise APIAuthError(msg)

        max_retries = int(cfg.get("max_retries", 3))
        super().__init__(max_retries=max_retries)

        frac = cfg.get("proactive_rpm_fraction")
        proactive = float(frac) if frac is not None else None
        self._monitor = APIMonitor(
            int(cfg["max_requests_per_minute"]),
            proactive_fraction=proactive,
        )
        self._cfg = cfg
        genai.configure(api_key=key)

    def generate(self, system_prompt: str, user_prompt: str, model: str) -> str:
        return self._with_exponential_backoff(
            lambda: self._generate_once(system_prompt, user_prompt, model),
        )

    def _generate_once(self, system_prompt: str, user_prompt: str, model: str) -> str:
        self._monitor.record_request()
        timeout = float(self._cfg.get("timeout_seconds", 90))
        gm = genai.GenerativeModel(
            model_name=model,
            system_instruction=system_prompt,
        )
        try:
            response = gm.generate_content(
                user_prompt,
                request_options={"timeout": timeout},
            )
        except google_exceptions.TooManyRequests as exc:
            raise RateLimitError(str(exc)) from exc
        except (google_exceptions.DeadlineExceeded, google_exceptions.RetryError) as exc:
            raise APITimeoutError(str(exc)) from exc
        except google_exceptions.Unauthenticated as exc:
            raise APIAuthError(str(exc)) from exc
        except google_exceptions.PermissionDenied as exc:
            raise APIAuthError(str(exc)) from exc
        except google_exceptions.NotFound as exc:
            hint = (
                "Model not found for this API (often retired/wrong id). "
                "Update gemini.model in config/api_config.yaml "
                "(e.g. gemini-2.0-flash). See https://ai.google.dev/gemini-api/docs/models"
            )
            raise APIClientError(f"{exc}\n{hint}") from exc
        except Exception as exc:
            raise APIClientError(str(exc)) from exc

        try:
            text = response.text
        except (ValueError, AttributeError):
            return ""
        return (text or "").strip()
