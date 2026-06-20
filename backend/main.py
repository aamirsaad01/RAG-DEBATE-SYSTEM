"""FastAPI application entrypoint."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.middleware.error_handler import (
    http_exception_handler,
    unhandled_exception_handler,
    validation_exception_handler,
)
from backend.routes import debates, health, knowledge_base

app = FastAPI(
    title="RAG Debate API",
    description="Multi-agent RAG debate orchestration",
    version="0.1.0",
)

app.include_router(debates.router)
app.include_router(health.router)
app.include_router(knowledge_base.router)

app.add_exception_handler(StarletteHTTPException, http_exception_handler)
app.add_exception_handler(RequestValidationError, validation_exception_handler)
app.add_exception_handler(Exception, unhandled_exception_handler)
