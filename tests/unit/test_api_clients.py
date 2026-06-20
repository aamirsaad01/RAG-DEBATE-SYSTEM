"""Retry / backoff behavior on :class:`src.api_clients.base_client.BaseAPIClient`."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from src.api_clients.base_client import BaseAPIClient
from src.api_clients.exceptions import RateLimitError


class _RetryProbe(BaseAPIClient):
    """Minimal concrete client exposing backoff-wrapped operation."""

    def __init__(self, operation, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._operation = operation

    def generate(self, system_prompt: str, user_prompt: str, model: str) -> str:
        return self._with_exponential_backoff(self._operation)


def test_exponential_backoff_retries_rate_limit_then_succeeds() -> None:
    attempts = {"count": 0}

    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise RateLimitError("simulated 429")
        return "success"

    client = _RetryProbe(flaky, max_retries=3)

    with patch("src.api_clients.base_client.time.sleep") as sleep_mock:
        text = client.generate("sys", "user", "model")

    assert text == "success"
    assert attempts["count"] == 3
    # Backoff schedule: 1s then 2s after first two failures.
    sleep_mock.assert_any_call(1)
    sleep_mock.assert_any_call(2)


def test_rate_limit_exhausts_retries() -> None:
    calls = {"n": 0}

    def always_rate_limited() -> str:
        calls["n"] += 1
        raise RateLimitError("429")

    client = _RetryProbe(always_rate_limited, max_retries=2)

    with patch("src.api_clients.base_client.time.sleep"):
        with pytest.raises(RateLimitError):
            client.generate("", "", "")

    assert calls["n"] == 3
