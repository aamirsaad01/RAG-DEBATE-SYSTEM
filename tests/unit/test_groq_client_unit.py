"""Groq client with SDK mocked."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from src.api_clients.groq_client import GroqClient


def _cfg() -> dict:
    return {
        "api_key": "test-key",
        "model": "llama-test",
        "max_requests_per_minute": 50,
        "timeout_seconds": 5,
        "max_retries": 1,
    }


def test_groq_generate_returns_message_content() -> None:
    choice = MagicMock()
    choice.message.content = "  reply text  "
    completion = MagicMock()
    completion.choices = [choice]
    mock_create = MagicMock(return_value=completion)
    mock_chat = MagicMock()
    mock_chat.completions.create = mock_create
    mock_client = MagicMock()
    mock_client.chat = mock_chat

    with patch("src.api_clients.groq_client.Groq", return_value=mock_client):
        client = GroqClient(api_key="test-key", config=_cfg())
        out = client.generate("sys", "user", "llama-test")

    assert out == "reply text"
    mock_create.assert_called_once()


def test_groq_maps_rate_limit_to_custom_exception() -> None:
    from groq import RateLimitError as GroqRateLimitError

    fake_resp = MagicMock()
    fake_resp.request = MagicMock()
    mock_create = MagicMock(
        side_effect=GroqRateLimitError("429", response=fake_resp, body=None),
    )
    mock_chat = MagicMock()
    mock_chat.completions.create = mock_create
    mock_client = MagicMock()
    mock_client.chat = mock_chat

    with patch("src.api_clients.groq_client.Groq", return_value=mock_client):
        with patch("src.api_clients.base_client.time.sleep"):
            client = GroqClient(api_key="test-key", config=_cfg())
            from src.api_clients.exceptions import RateLimitError as RL

            with pytest.raises(RL):
                client.generate("s", "u", "m")
