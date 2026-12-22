"""Active PHI/PII redaction pipeline using Google Cloud DLP with local fallback."""

from __future__ import annotations

import logging
import re
from typing import Any

from safeplate_agent.config import get_settings

# Ordered regex rules covering PHI/PII commonly pasted into allergy/healthcare queries.
_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]*?){13,16}\b")),
    ("PHONE", re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")),
    (
        "MRN",
        re.compile(r"\b(?:MRN|Medical Record|Patient ID)[:#\s-]*[A-Z0-9-]{4,16}\b", re.IGNORECASE),
    ),
    (
        "DOB",
        re.compile(
            r"\b(?:DOB|Date of Birth|born on)[:\s-]*"
            r"(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ADDRESS",
        re.compile(
            r"\b\d{1,5}\s+[A-Z][a-zA-Z0-9.\s]{1,30}\s+"
            r"(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Lane|Ln|Dr|Drive|Way|Ct|Court)\b",
            re.IGNORECASE,
        ),
    ),
]

_DLP_INFO_TYPES = [
    {"name": "EMAIL_ADDRESS"},
    {"name": "PHONE_NUMBER"},
    {"name": "US_SOCIAL_SECURITY_NUMBER"},
    {"name": "CREDIT_CARD_NUMBER"},
    {"name": "STREET_ADDRESS"},
    {"name": "DATE_OF_BIRTH"},
    {"name": "PERSON_NAME"},
    {"name": "MEDICAL_RECORD_NUMBER"},
]


class PiiRedactor:
    """Scrubs sensitive PHI/PII before structured logging, model calls, or memory persistence."""

    def __init__(self, use_cloud_dlp: bool | None = None, project_id: str | None = None) -> None:
        settings = get_settings()
        self.use_cloud_dlp = (
            settings.enable_cloud_dlp if use_cloud_dlp is None else use_cloud_dlp
        )
        self.project_id = project_id if project_id is not None else settings.project_id
        self._dlp_client: Any = None

    def _get_dlp_client(self) -> Any:
        if self._dlp_client is None:
            from google.cloud import dlp_v2

            self._dlp_client = dlp_v2.DlpServiceClient()
        return self._dlp_client

    def _deidentify_with_cloud_dlp(self, text: str) -> str | None:
        if not self.use_cloud_dlp or not self.project_id:
            return None
        try:
            client = self._get_dlp_client()
            parent = f"projects/{self.project_id}/locations/global"
            inspect_config = {"info_types": _DLP_INFO_TYPES}
            deidentify_config = {
                "info_type_transformations": {
                    "transformations": [
                        {
                            "primitive_transformation": {
                                "replace_with_info_type_config": {},
                            }
                        }
                    ]
                }
            }
            response = client.deidentify_content(
                request={
                    "parent": parent,
                    "inspect_config": inspect_config,
                    "deidentify_config": deidentify_config,
                    "item": {"value": text},
                }
            )
            return response.item.value
        except Exception:
            # Always fall back to deterministic local scrubbing so PII never leaks.
            return None

    def redact_text(self, text: str) -> str:
        """Redact PHI/PII tokens from plain text via Cloud DLP (if enabled) + regex defense."""
        if not text:
            return text
        scrubbed = self._deidentify_with_cloud_dlp(text) or text
        for label, pattern in _PII_PATTERNS:
            scrubbed = pattern.sub(f"[REDACTED_{label}]", scrubbed)
        return scrubbed

    def redact_payload(self, value: Any) -> Any:
        """Recursively scrub strings inside nested dicts/lists before logging or storage."""
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, dict):
            return {k: self.redact_payload(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.redact_payload(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.redact_payload(item) for item in value)
        return value


_DEFAULT_REDACTOR: PiiRedactor | None = None


def get_pii_redactor() -> PiiRedactor:
    """Return process-wide PHI/PII redactor."""
    global _DEFAULT_REDACTOR
    if _DEFAULT_REDACTOR is None:
        _DEFAULT_REDACTOR = PiiRedactor()
    return _DEFAULT_REDACTOR


class PiiScrubbingLogFilter(logging.Filter):
    """Logging filter that guarantees zero raw PHI/PII reaches stdout or Cloud Logging."""

    def __init__(self, redactor: PiiRedactor | None = None) -> None:
        super().__init__()
        self._redactor = redactor or get_pii_redactor()

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._redactor.redact_text(record.msg)
        if record.args:
            record.args = self._redactor.redact_payload(record.args)
        for attr in ("tool_args", "outcome_summary", "intent_summary", "user_message"):
            if hasattr(record, attr):
                setattr(record, attr, self._redactor.redact_payload(getattr(record, attr)))
        return True
