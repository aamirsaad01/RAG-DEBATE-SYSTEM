"""Debate lifecycle endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException, status

from backend.schemas.debate import (
    DebateStartRequest,
    DebateStartResponse,
    DebateStatusResponse,
    DebateStopResponse,
    DebateTranscriptResponse,
)
from backend.services import debate_service

router = APIRouter(tags=["debates"])


@router.post("/debate/start", response_model=DebateStartResponse)
async def start_debate(body: DebateStartRequest, background_tasks: BackgroundTasks) -> DebateStartResponse:
    debate_id = debate_service.create_debate(body.topic, body.max_turns)
    background_tasks.add_task(debate_service.run_debate_graph, debate_id)
    return DebateStartResponse(debate_id=debate_id)


@router.get("/debate/{debate_id}/status", response_model=DebateStatusResponse)
async def debate_status(debate_id: str) -> DebateStatusResponse:
    meta = debate_service.session_meta(debate_id)
    if meta is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "debate_not_found", "detail": f"No session for id {debate_id}"},
        )
    st = debate_service.get_current_state(debate_id)
    assert st is not None
    return DebateStatusResponse(
        debate_id=debate_id,
        run_status=str(meta.get("run_status", "unknown")),
        state=st,
        error=meta.get("error"),
    )


@router.get("/debate/{debate_id}/transcript", response_model=DebateTranscriptResponse)
async def debate_transcript(debate_id: str) -> DebateTranscriptResponse:
    st = debate_service.get_current_state(debate_id)
    if st is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "debate_not_found", "detail": f"No session for id {debate_id}"},
        )
    hist = st.get("conversation_history") or []
    if not isinstance(hist, list):
        hist = []
    return DebateTranscriptResponse(debate_id=debate_id, conversation_history=hist)


@router.post("/debate/{debate_id}/stop", response_model=DebateStopResponse)
async def debate_stop(debate_id: str) -> DebateStopResponse:
    updated = debate_service.stop_debate(debate_id)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "debate_not_found", "detail": f"No session for id {debate_id}"},
        )
    ds = str(updated.get("debate_status", "completed"))
    return DebateStopResponse(
        debate_id=debate_id,
        debate_status=ds,
        message="Session marked completed.",
    )
