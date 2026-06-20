"""Typed exceptions for LLM API clients."""


class APIClientError(Exception):
    """Base class for transport and provider failures."""


class RateLimitError(APIClientError):
    """429 / quota / proactive RPM guard triggered."""


class APITimeoutError(APIClientError):
    """Request timed out waiting for the provider."""


class APIAuthError(APIClientError):
    """Authentication or authorization failed (e.g. invalid API key)."""
