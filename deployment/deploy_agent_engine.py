"""Deploy SafePlate ADK agent to Vertex AI Agent Engine with Cloud Trace enabled.

Usage:
    GOOGLE_CLOUD_PROJECT=<your-project-id> \
    VERTEX_STAGING_BUCKET=gs://<your-staging-bucket> \
    uv run python deployment/deploy_agent_engine.py
"""

from __future__ import annotations

import os
import sys

from safeplate_agent.agent import root_agent
from safeplate_agent.observability import configure_structured_logging


def deploy_to_agent_engine() -> str:
    """Wrap root_agent in AdkApp(enable_tracing=True) and deploy to Vertex AI Agent Engine."""
    logger = configure_structured_logging()
    project_id = os.environ["GOOGLE_CLOUD_PROJECT"]
    location = os.getenv("VERTEX_AGENT_ENGINE_LOCATION", "us-central1")
    staging_bucket = os.environ["VERTEX_STAGING_BUCKET"]

    import vertexai
    from vertexai import agent_engines
    from vertexai.preview.reasoning_engines import AdkApp

    vertexai.init(project=project_id, location=location, staging_bucket=staging_bucket)
    adk_app = AdkApp(agent=root_agent, enable_tracing=True)

    remote_agent = agent_engines.create(
        adk_app,
        display_name="safeplate-allergy-coach",
        description="SafePlate Allergy-Safe Pantry & Meal Safety Coach (ADK multi-agent).",
        requirements=[
            "google-adk>=1.18.0",
            "google-genai>=1.0.0",
            "pydantic>=2.10.0",
            "google-cloud-logging>=3.11.0",
            "google-cloud-secret-manager>=2.21.0",
            "google-cloud-dlp>=3.25.0",
            "opentelemetry-exporter-gcp-trace>=1.8.0",
        ],
        extra_packages=["safeplate_agent", "data"],
    )
    logger.info(
        "Deployed SafePlate to Vertex AI Agent Engine",
        extra={
            "event": "agent_engine_deployed",
            "status": "ok",
            "outcome_summary": remote_agent.resource_name,
        },
    )
    return remote_agent.resource_name


if __name__ == "__main__":
    resource = deploy_to_agent_engine()
    sys.stdout.write(f"Deployed Agent Engine resource: {resource}\n")
