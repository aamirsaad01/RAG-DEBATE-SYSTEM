"""Debate API request/response models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class DebateStartRequest(BaseModel):
    topic: str = Field(..., min_length=1, description="Debate resolution / topic text")
    max_turns: int = Field(..., ge=1, le=20, description="Speech turns before adjudication")


class DebateStartResponse(BaseModel):
    debate_id: str
    message: str = "Debate session started; graph running in background."


class DebateStatusResponse(BaseModel):
    debate_id: str
    run_status: str = Field(
        ...,
        description="pending | running | completed | failed | stopped",
    )
    state: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class DebateTranscriptResponse(BaseModel):
    debate_id: str
    conversation_history: list[dict[str, Any]]


class DebateStopResponse(BaseModel):
    debate_id: str
    debate_status: str
    message: str


class KBSearchResponse(BaseModel):
    query: str
    top_k: int
    results: list[dict[str, Any]]


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "rag-debate-backend"
