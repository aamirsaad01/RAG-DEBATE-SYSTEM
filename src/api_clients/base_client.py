"""Abstract API client with exponential backoff on transient failures."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Callable

from src.api_clients.exceptions import APIAuthError, APITimeoutError, RateLimitError


class BaseAPIClient(ABC):
    """
    Provider clients inherit from this class and implement :meth:`generate`.

    Retries up to ``max_retries`` times after failures with sleeps **1s, 2s, 4s**
    between attempts when :class:`RateLimitError` or :class:`APITimeoutError` is raised.
    :class:`APIAuthError` is never retried.
    """

    backoff_seconds: tuple[int, int, int] = (1, 2, 4)

    def __init__(self, *, max_retries: int = 3) -> None:
        self._max_retries = max(0, max_retries)

    def _with_exponential_backoff(self, operation: Callable[[], str]) -> str:
        last_rate_or_timeout: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                return operation()
            except APIAuthError:
                raise
            except (RateLimitError, APITimeoutError) as exc:
                last_rate_or_timeout = exc
                if attempt >= self._max_retries:
                    raise
                delay = self.backoff_seconds[attempt] if attempt < len(self.backoff_seconds) else self.backoff_seconds[-1]
                time.sleep(delay)
        assert last_rate_or_timeout is not None
        raise last_rate_or_timeout

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str, model: str) -> str:
        """Run a chat-style completion with provider-specific transport."""
