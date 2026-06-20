"""Shared API envelope models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ErrorBody(BaseModel):
    """Structured error payload for all non-2xx responses."""

    error: str = Field(..., description="Short error code or category")
    detail: str | dict[str, Any] | list[Any] | None = Field(
        default=None,
        description="Human-readable message or structured detail",
    )


class OkEnvelope(BaseModel):
    """Optional wrapper for success payloads with metadata."""

    ok: bool = True
    data: dict[str, Any] | list[Any] | None = None
