"""Groq chat completions client with backoff and RPM monitoring."""

from __future__ import annotations

from typing import Any

from groq import APIConnectionError as GroqAPIConnectionError
from groq import APITimeoutError as GroqAPITimeoutError
from groq import AuthenticationError as GroqAuthenticationError
from groq import Groq
from groq import RateLimitError as GroqRateLimitError

from src.api_clients.api_monitor import APIMonitor
from src.api_clients.base_client import BaseAPIClient
from src.api_clients.config_loader import load_api_config
from src.api_clients.exceptions import APIAuthError, APIClientError, APITimeoutError, RateLimitError
from src.config.settings import get_settings


def _groq_cfg() -> dict[str, Any]:
    return load_api_config()["groq"]


class GroqClient(BaseAPIClient):
    """Thin wrapper around the Groq SDK with proactive RPM limits and retries."""

    def __init__(self, *, api_key: str | None = None, config: dict[str, Any] | None = None) -> None:
        cfg = config or _groq_cfg()
        settings = get_settings()
        key = (api_key or (cfg.get("api_key") or "").strip() or settings.groq_api_key).strip()
        if not key:
            msg = "Groq API key missing: set GROQ_API_KEY or config/api_config.yaml groq.api_key"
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
        self._client = Groq(api_key=key)

    def generate(self, system_prompt: str, user_prompt: str, model: str) -> str:
        return self._with_exponential_backoff(
            lambda: self._generate_once(system_prompt, user_prompt, model),
        )

    def _generate_once(self, system_prompt: str, user_prompt: str, model: str) -> str:
        self._monitor.record_request()
        timeout = float(self._cfg.get("timeout_seconds", 60))
        try:
            completion = self._client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                timeout=timeout,
            )
        except GroqRateLimitError as exc:
            raise RateLimitError(str(exc)) from exc
        except GroqAPITimeoutError as exc:
            raise APITimeoutError(str(exc)) from exc
        except GroqAuthenticationError as exc:
            raise APIAuthError(str(exc)) from exc
        except GroqAPIConnectionError as exc:
            raise APITimeoutError(str(exc)) from exc
        except Exception as exc:
            raise APIClientError(str(exc)) from exc

        choice = completion.choices[0].message
        return (choice.content or "").strip()
