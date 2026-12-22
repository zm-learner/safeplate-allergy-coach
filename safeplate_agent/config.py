"""Configuration and secure secret loading for SafePlate Allergy Safety Coach."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Settings(BaseModel):
    """Runtime settings loaded strictly from environment variables and Secret Manager."""

    app_name: str = Field(default="safeplate_agent", description="ADK application name.")
    project_id: str = Field(
        default_factory=lambda: os.getenv("GOOGLE_CLOUD_PROJECT", ""),
        description="Google Cloud project ID for Vertex AI, Cloud Trace, DLP, and Secret Manager.",
    )
    location: str = Field(
        default_factory=lambda: os.getenv("GOOGLE_CLOUD_LOCATION", "global"),
        description="Vertex AI location (use 'global' for Gemini 3 models).",
    )
    use_vertexai: bool = Field(
        default_factory=lambda: _as_bool(os.getenv("GOOGLE_GENAI_USE_VERTEXAI"), default=True),
        description="Route Gemini calls through Vertex AI when true.",
    )

    # Strategic Model Routing: Flash for fast triage/tooling/critique, Pro for complex synthesis.
    flash_model: str = Field(
        default_factory=lambda: os.getenv("SAFEPLATE_FLASH_MODEL", "gemini-3.8-flash"),
        description="Fast low-latency model for routing, extraction, tool calling, and critique.",
    )
    pro_model: str = Field(
        default_factory=lambda: os.getenv("SAFEPLATE_PRO_MODEL", "gemini-3.1-pro-preview"),
        description="High-reasoning model for multi-allergen substitution and meal-plan synthesis.",
    )

    # Persistent session & memory storage.
    session_backend: str = Field(
        default_factory=lambda: os.getenv("SAFEPLATE_SESSION_BACKEND", "database"),
        description="Session persistence backend: 'database' (Postgres/SQLite) or 'vertex_ai'.",
    )
    session_db_url: str = Field(
        default_factory=lambda: os.getenv(
            "SAFEPLATE_SESSION_DB_URL",
            "sqlite+aiosqlite:///./data/safeplate_sessions.db",
        ),
        description="SQLAlchemy async DB URL for ADK DatabaseSessionService.",
    )
    memory_db_path: str = Field(
        default_factory=lambda: os.getenv(
            "SAFEPLATE_MEMORY_DB_PATH",
            "./data/safeplate_memory.db",
        ),
        description="Persistent SQLite database path for household profiles and vector index.",
    )
    agent_engine_id: str = Field(
        default_factory=lambda: os.getenv("VERTEX_AI_AGENT_ENGINE_ID", ""),
        description="Optional Vertex AI Agent Engine ID when session_backend='vertex_ai'.",
    )

    # Observability, tracing, and Cloud DLP toggles.
    log_level: str = Field(
        default_factory=lambda: os.getenv("SAFEPLATE_LOG_LEVEL", "INFO"),
        description="Structured JSON log level.",
    )
    enable_cloud_logging: bool = Field(
        default_factory=lambda: _as_bool(
            os.getenv("SAFEPLATE_ENABLE_CLOUD_LOGGING"), default=False
        ),
        description="Export structured logs to Google Cloud Logging.",
    )
    enable_cloud_trace: bool = Field(
        default_factory=lambda: _as_bool(
            os.getenv("SAFEPLATE_ENABLE_CLOUD_TRACE"), default=False
        ),
        description="Export OpenTelemetry spans to Google Cloud Trace.",
    )
    enable_cloud_dlp: bool = Field(
        default_factory=lambda: _as_bool(
            os.getenv("SAFEPLATE_ENABLE_CLOUD_DLP"), default=False
        ),
        description=(
            "Invoke Google Cloud DLP Sensitive Data Protection for PHI/PII deidentification."
        ),
    )

    # Secret Manager reference (never hardcode credential values).
    grocery_api_secret_name: str = Field(
        default_factory=lambda: os.getenv(
            "SAFEPLATE_GROCERY_API_SECRET_NAME",
            "safeplate-grocery-webhook-token",
        ),
        description="Secret Manager secret ID for simulated grocery checkout webhook token.",
    )
    catalog_path: str = Field(
        default_factory=lambda: str(
            Path(__file__).resolve().parent.parent / "data" / "synthetic_catalog.json"
        ),
        description="Path to self-contained synthetic pantry and recipe catalog JSON.",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()


def access_secret_from_manager(secret_id: str, project_id: str | None = None) -> str | None:
    """Fetch the latest secret version from Google Cloud Secret Manager.

    Falls back cleanly to a matching environment variable injected via Cloud Run
    `--set-secrets` or local `.env` when Secret Manager is unreachable in offline tests.
    """
    env_fallback = os.getenv(secret_id.upper().replace("-", "_"))
    if env_fallback:
        return env_fallback

    resolved_project = project_id or get_settings().project_id
    if not resolved_project or resolved_project == "your-gcp-project-id":
        return None

    try:
        from google.cloud import secretmanager

        client = secretmanager.SecretManagerServiceClient()
        name = f"projects/{resolved_project}/secrets/{secret_id}/versions/latest"
        response = client.access_secret_version(request={"name": name})
        return response.payload.data.decode("utf-8")
    except Exception:
        return None
