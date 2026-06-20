"""Gemini client with Google SDK mocked."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.api_clients.gemini_client import GeminiClient


def _cfg() -> dict:
    return {
        "api_key": "test-google",
        "model": "gemini-test",
        "max_requests_per_minute": 20,
        "timeout_seconds": 10,
        "max_retries": 1,
    }


def test_gemini_generate_returns_text() -> None:
    response = MagicMock()
    response.text = "  verdict body  "

    gm = MagicMock()
    gm.generate_content = MagicMock(return_value=response)

    with (
        patch("src.api_clients.gemini_client.genai.configure"),
        patch("src.api_clients.gemini_client.genai.GenerativeModel", return_value=gm),
    ):
        client = GeminiClient(api_key="test-google", config=_cfg())
        out = client.generate("sys", "user", "gemini-test")

    assert out == "verdict body"
    gm.generate_content.assert_called_once()


def test_gemini_too_many_requests_maps_to_rate_limit() -> None:
    from google.api_core import exceptions as google_exceptions

    gm = MagicMock()
    gm.generate_content = MagicMock(side_effect=google_exceptions.TooManyRequests("429"))

    with (
        patch("src.api_clients.gemini_client.genai.configure"),
        patch("src.api_clients.gemini_client.genai.GenerativeModel", return_value=gm),
        patch("src.api_clients.base_client.time.sleep"),
    ):
        client = GeminiClient(api_key="test-google", config=_cfg())
        from src.api_clients.exceptions import RateLimitError

        with pytest.raises(RateLimitError):
            client.generate("s", "u", "m")
