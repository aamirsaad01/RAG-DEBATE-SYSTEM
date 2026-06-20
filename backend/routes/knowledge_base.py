"""Knowledge base (vector) search."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, status

from backend.schemas.debate import KBSearchResponse
from src.config.settings import get_project_root
from src.vector_store.query_engine import query_vector_db

router = APIRouter(tags=["knowledge_base"])


@router.get("/kb/search", response_model=KBSearchResponse)
async def kb_search(
    q: str = Query(..., min_length=1, description="Semantic search query"),
    top_k: int = Query(5, ge=1, le=50),
) -> KBSearchResponse:
    try:
        hits = query_vector_db(q, top_k, project_root=get_project_root())
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "vector_search_failed", "detail": str(exc)},
        ) from exc
    return KBSearchResponse(query=q, top_k=top_k, results=hits)
