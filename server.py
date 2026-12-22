"""Cloud Run FastAPI entry point wrapping the SafePlate ADK multi-agent app."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import BackgroundTasks
from google.adk.cli.fast_api import get_fast_api_app
from pydantic import BaseModel, Field

from safeplate_agent.config import get_settings
from safeplate_agent.memory import consolidate_session_memory_async, get_memory_store
from safeplate_agent.observability import (
    configure_distributed_tracing,
    configure_structured_logging,
)

settings = get_settings()
logger = configure_structured_logging(
    level=settings.log_level,
    enable_cloud_logging=settings.enable_cloud_logging,
)
tracer = configure_distributed_tracing(enable_cloud_trace=settings.enable_cloud_trace)

AGENTS_DIR = str(Path(__file__).resolve().parent)

if settings.session_backend.lower() == "vertex_ai" and settings.agent_engine_id:
    SESSION_SERVICE_URI = (
        f"agentengine://projects/{settings.project_id}/locations/{settings.location}"
        f"/reasoningEngines/{settings.agent_engine_id}"
    )
else:
    if settings.session_db_url.startswith("sqlite"):
        db_file = settings.session_db_url.split("///", 1)[-1]
        if db_file and db_file != ":memory:":
            Path(db_file).parent.mkdir(parents=True, exist_ok=True)
    SESSION_SERVICE_URI = settings.session_db_url

app = get_fast_api_app(
    agents_dir=AGENTS_DIR,
    session_service_uri=SESSION_SERVICE_URI,
    web=True,
    a2a=True,
    trace_to_cloud=settings.enable_cloud_trace,
    otel_to_cloud=settings.enable_cloud_trace,
)


class MemoryConsolidationRequest(BaseModel):
    """Payload for triggering non-blocking async session memory consolidation."""

    session_id: str = Field(..., min_length=1, max_length=128)
    user_id: str = Field(..., min_length=1, max_length=128)
    state_snapshot: dict[str, Any] = Field(default_factory=dict)


@app.get("/health")
async def health() -> dict[str, Any]:
    """Liveness and readiness probe for Cloud Run (avoids GFE-reserved /healthz)."""
    return {
        "status": "ok",
        "service": settings.app_name,
        "flash_model": settings.flash_model,
        "pro_model": settings.pro_model,
        "cloud_trace_enabled": settings.enable_cloud_trace,
        "cloud_dlp_enabled": settings.enable_cloud_dlp,
    }


@app.post("/api/v1/memory/consolidate")
async def schedule_memory_consolidation(
    request: MemoryConsolidationRequest,
    background_tasks: BackgroundTasks,
) -> dict[str, str]:
    """Schedule async memory consolidation off the HTTP request path."""
    store = get_memory_store()
    background_tasks.add_task(
        consolidate_session_memory_async,
        store=store,
        session_id=request.session_id,
        user_id=request.user_id,
        state_snapshot=request.state_snapshot,
    )
    logger.info(
        "Queued async memory consolidation via FastAPI BackgroundTasks",
        extra={
            "event": "background_memory_queued",
            "session_id": request.session_id,
            "user_id": request.user_id,
            "status": "queued",
        },
    )
    return {"status": "queued", "session_id": request.session_id}


def main() -> None:
    """Start Uvicorn server for local execution or Cloud Run container entrypoint."""
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port, log_config=None)


if __name__ == "__main__":
    main()
