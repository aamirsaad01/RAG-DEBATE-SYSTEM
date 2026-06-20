"""Register JSON error handlers (``error`` + ``detail``)."""

from __future__ import annotations

from typing import Any

from fastapi import Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException


async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    payload = _normalize_http_detail(exc.detail)
    return JSONResponse(payload, status_code=exc.status_code)


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        {
            "error": "validation_error",
            "detail": exc.errors(),
        },
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        {
            "error": exc.__class__.__name__,
            "detail": str(exc),
        },
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
    )


def _normalize_http_detail(detail: Any) -> dict[str, Any]:
    if isinstance(detail, dict) and "error" in detail:
        return {
            "error": str(detail.get("error", "HTTPException")),
            "detail": detail.get("detail"),
        }
    return {"error": "HTTPException", "detail": detail}
