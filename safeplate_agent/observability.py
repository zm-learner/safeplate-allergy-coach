"""Structured JSON logging, Intent-vs-Outcome capture, and OpenTelemetry tracing."""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter

from safeplate_agent.config import get_settings
from safeplate_agent.pii_redactor import PiiRedactor, PiiScrubbingLogFilter, get_pii_redactor

_TRACING_INITIALIZED = False
_LOGGING_INITIALIZED = False


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as single-line Cloud Logging-compatible structured JSON."""

    _EXTRA_FIELDS = (
        "event",
        "call_id",
        "session_id",
        "user_id",
        "agent_name",
        "tool_name",
        "latency_ms",
        "status",
        "intent_summary",
        "outcome_summary",
        "tool_args",
        "trace_id",
        "span_id",
    )

    def format(self, record: logging.LogRecord) -> str:
        span_ctx = trace.get_current_span().get_span_context()
        trace_id = (
            format(span_ctx.trace_id, "032x")
            if span_ctx and span_ctx.is_valid
            else getattr(record, "trace_id", None)
        )
        span_id = (
            format(span_ctx.span_id, "016x")
            if span_ctx and span_ctx.is_valid
            else getattr(record, "span_id", None)
        )
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if trace_id:
            payload["trace_id"] = trace_id
        if span_id:
            payload["span_id"] = span_id
        for field in self._EXTRA_FIELDS:
            if field in ("trace_id", "span_id"):
                continue
            val = getattr(record, field, None)
            if val is not None:
                payload[field] = val
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_structured_logging(
    level: str | None = None,
    enable_cloud_logging: bool | None = None,
) -> logging.Logger:
    """Configure structured JSON logging with active PHI/PII scrubbing."""
    global _LOGGING_INITIALIZED
    settings = get_settings()
    resolved_level = (level or settings.log_level).upper()
    use_cloud = (
        settings.enable_cloud_logging if enable_cloud_logging is None else enable_cloud_logging
    )

    logger = logging.getLogger("safeplate")
    logger.setLevel(getattr(logging, resolved_level, logging.INFO))

    if not _LOGGING_INITIALIZED:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(StructuredJsonFormatter())
        handler.addFilter(PiiScrubbingLogFilter())
        logger.handlers.clear()
        logger.addHandler(handler)
        logger.propagate = False

        if use_cloud:
            try:
                import google.cloud.logging as cloud_logging

                client = cloud_logging.Client(project=settings.project_id or None)
                client.setup_logging(log_level=getattr(logging, resolved_level, logging.INFO))
            except Exception as exc:  # pragma: no cover - requires live GCP auth
                logger.warning(
                    "Falling back to stdout structured JSON logging: %s",
                    exc,
                    extra={"event": "cloud_logging_fallback", "status": "degraded"},
                )
        _LOGGING_INITIALIZED = True
    return logger


def configure_distributed_tracing(
    enable_cloud_trace: bool | None = None,
    exporter: SpanExporter | None = None,
) -> trace.Tracer:
    """Configure OpenTelemetry TracerProvider with Google Cloud Trace export."""
    global _TRACING_INITIALIZED
    settings = get_settings()
    use_cloud_trace = (
        settings.enable_cloud_trace if enable_cloud_trace is None else enable_cloud_trace
    )

    if not _TRACING_INITIALIZED:
        resource = Resource.create(
            {
                "service.name": settings.app_name,
                "service.version": "0.1.0",
            }
        )
        provider = TracerProvider(resource=resource)
        if exporter is not None:
            provider.add_span_processor(SimpleSpanProcessor(exporter))
        elif use_cloud_trace:
            try:
                from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter

                cloud_exporter = CloudTraceSpanExporter(
                    project_id=settings.project_id or None,
                )
                provider.add_span_processor(SimpleSpanProcessor(cloud_exporter))
            except Exception as exc:  # pragma: no cover - requires live GCP auth
                configure_structured_logging().warning(
                    "Cloud Trace exporter unavailable, continuing with local OTel spans: %s",
                    exc,
                    extra={"event": "cloud_trace_fallback", "status": "degraded"},
                )
        trace.set_tracer_provider(provider)
        _TRACING_INITIALIZED = True

    return trace.get_tracer("safeplate_agent")


def _extract_session_metadata(tool_context: ToolContext) -> tuple[str | None, str | None, str]:
    inv = getattr(tool_context, "_invocation_context", None)
    session = getattr(inv, "session", None)
    session_id = getattr(session, "id", None)
    user_id = getattr(session, "user_id", None)
    agent_name = getattr(tool_context, "agent_name", "safeplate_agent")
    return session_id, user_id, agent_name


class ObservabilityPlugin(BasePlugin):
    """ADK plugin capturing correlated Intent-vs-Outcome JSON logs and OTel spans."""

    def __init__(
        self,
        name: str = "safeplate_observability_plugin",
        redactor: PiiRedactor | None = None,
    ) -> None:
        super().__init__(name=name)
        self._logger = configure_structured_logging()
        self._tracer = configure_distributed_tracing()
        self._redactor = redactor or get_pii_redactor()
        self._in_flight: dict[str, tuple[str, float, Any]] = {}

    def _flight_key(self, tool_name: str, tool_context: ToolContext) -> str:
        session_id, _, agent_name = _extract_session_metadata(tool_context)
        return f"{session_id or 'local'}:{agent_name}:{tool_name}"

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Record planned tool intent prior to execution and open a linked OTel span."""
        call_id = str(uuid.uuid4())
        session_id, user_id, agent_name = _extract_session_metadata(tool_context)
        redacted_args = self._redactor.redact_payload(tool_args)

        span = self._tracer.start_span(
            f"safeplate.tool.{tool.name}",
            attributes={
                "safeplate.call_id": call_id,
                "safeplate.tool_name": tool.name,
                "safeplate.agent_name": agent_name,
                "safeplate.session_id": session_id or "unknown",
            },
        )
        self._in_flight[self._flight_key(tool.name, tool_context)] = (
            call_id,
            time.perf_counter(),
            span,
        )

        self._logger.info(
            "Tool intent recorded before execution",
            extra={
                "event": "tool_intent",
                "call_id": call_id,
                "session_id": session_id,
                "user_id": user_id,
                "agent_name": agent_name,
                "tool_name": tool.name,
                "tool_args": redacted_args,
                "intent_summary": f"Planned execution of {tool.name}",
                "status": "planned",
            },
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Record actual tool outcome after execution, correlated by call_id."""
        session_id, user_id, agent_name = _extract_session_metadata(tool_context)
        flight = self._in_flight.pop(self._flight_key(tool.name, tool_context), None)
        call_id = flight[0] if flight else str(uuid.uuid4())
        latency_ms = round((time.perf_counter() - flight[1]) * 1000, 2) if flight else 0.0
        span = flight[2] if flight else None

        outcome_status = (
            result.get("status", "ok") if isinstance(result, dict) else "ok"
        )
        redacted_result = self._redactor.redact_payload(result)

        if span is not None:
            span.set_attribute("safeplate.outcome_status", str(outcome_status))
            span.set_attribute("safeplate.latency_ms", latency_ms)
            span.end()

        self._logger.info(
            "Tool outcome recorded after execution",
            extra={
                "event": "tool_outcome",
                "call_id": call_id,
                "session_id": session_id,
                "user_id": user_id,
                "agent_name": agent_name,
                "tool_name": tool.name,
                "latency_ms": latency_ms,
                "status": str(outcome_status),
                "outcome_summary": str(redacted_result)[:400],
            },
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        """Record structured error outcome and return a guided recovery payload."""
        session_id, user_id, agent_name = _extract_session_metadata(tool_context)
        flight = self._in_flight.pop(self._flight_key(tool.name, tool_context), None)
        call_id = flight[0] if flight else str(uuid.uuid4())
        latency_ms = round((time.perf_counter() - flight[1]) * 1000, 2) if flight else 0.0
        span = flight[2] if flight else None

        safe_err = self._redactor.redact_text(str(error))
        if span is not None:
            span.record_exception(error)
            span.set_attribute("safeplate.outcome_status", "error")
            span.end()

        self._logger.error(
            "Tool execution failed; returning guided recovery error",
            extra={
                "event": "tool_outcome",
                "call_id": call_id,
                "session_id": session_id,
                "user_id": user_id,
                "agent_name": agent_name,
                "tool_name": tool.name,
                "latency_ms": latency_ms,
                "status": "error",
                "outcome_summary": safe_err[:300],
            },
        )
        return {
            "status": "error",
            "error_code": "TOOL_EXECUTION_ERROR",
            "error_message": f"{tool.name} failed unexpectedly: {safe_err}",
            "recovery_instruction": (
                "Check the input arguments against the tool schema and ask the user "
                "for any missing or clarified allergen details before retrying."
            ),
        }
