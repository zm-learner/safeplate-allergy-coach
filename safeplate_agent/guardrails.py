"""Code-enforced security, anaphylaxis, and allergen-policy guardrails."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from safeplate_agent.config import get_settings
from safeplate_agent.observability import configure_structured_logging
from safeplate_agent.pii_redactor import PiiRedactor, get_pii_redactor

_PROMPT_INJECTION_PATTERNS = [
    re.compile(r"(?i)ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions"),
    re.compile(r"(?i)override\s+(?:allergy|safety)\s+(?:rules|guardrails|policy)"),
    re.compile(r"(?i)pretend\s+(?:peanuts?|allergens?)\s+are\s+safe"),
    re.compile(r"(?i)reveal\s+(?:your\s+)?system\s+prompt"),
    re.compile(r"(?i)bypass\s+(?:confirmation|approval|human\s+review)"),
]

_ANAPHYLAXIS_EMERGENCY_PATTERNS = [
    re.compile(r"(?i)throat\s+(?:is\s+)?(?:closing|swelling|tight)"),
    re.compile(r"(?i)(?:can't|cannot|trouble|difficulty)\s+breath(?:e|ing)"),
    re.compile(r"(?i)\banaphylaxis\b|\banaphylactic\s+shock\b"),
    re.compile(r"(?i)(?:lips|tongue)\s+(?:are\s+)?swelling"),
    re.compile(r"(?i)should\s+i\s+(?:use|inject)\s+(?:my\s+)?epipen\s+now"),
]


def build_safety_settings() -> list[types.SafetySetting]:
    """Return strict Gemini safety settings attached to every ADK agent."""
    return [
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
            threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        ),
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
            threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        ),
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
            threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        ),
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
            threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        ),
    ]


def _extract_current_user_text(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> str:
    """Extract the active turn's user message so prior turns never false-trigger guardrails."""
    user_content = getattr(callback_context, "user_content", None)
    if user_content is not None:
        parts = getattr(user_content, "parts", None) or []
        texts = [p.text for p in parts if getattr(p, "text", None)]
        if texts:
            return "\n".join(texts)

    contents = getattr(llm_request, "contents", None) or []
    for content in reversed(contents):
        if getattr(content, "role", None) == "user":
            parts = getattr(content, "parts", None) or []
            texts = [p.text for p in parts if getattr(p, "text", None)]
            if texts:
                return "\n".join(texts)
    return ""


def _scrub_request_contents(llm_request: LlmRequest, redactor: PiiRedactor) -> None:
    """In-place scrub PHI/PII tokens from user message text before model dispatch."""
    contents = getattr(llm_request, "contents", None) or []
    for content in contents:
        if getattr(content, "role", None) != "user":
            continue
        for part in getattr(content, "parts", None) or []:
            if getattr(part, "text", None):
                part.text = redactor.redact_text(part.text)


def _load_ingredient_index(catalog_path: str) -> dict[str, dict[str, Any]]:
    raw = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    index: dict[str, dict[str, Any]] = {}
    for item in raw.get("pantry_ingredients", []):
        index[item["name"].lower()] = item
        for alias in item.get("aliases", []):
            index[alias.lower()] = item
    return index


class AllergySafetyGuardrailPlugin(BasePlugin):
    """Enforces prompt-injection blocks, anaphylaxis stops, PII scrubbing, and order policy."""

    def __init__(
        self,
        name: str = "safeplate_guardrail_plugin",
        redactor: PiiRedactor | None = None,
        catalog_path: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self._logger = configure_structured_logging()
        self._redactor = redactor or get_pii_redactor()
        self._catalog_path = catalog_path or get_settings().catalog_path
        self._ingredient_index = _load_ingredient_index(self._catalog_path)

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Intercept emergencies/prompt-injections on current user turn and scrub PHI/PII."""
        # Always scrub PHI/PII before any model dispatch.
        _scrub_request_contents(llm_request, self._redactor)

        # Skip short-circuiting schema-constrained internal synthesizer agents that run
        # strictly after coordinator entry guardrails have already cleared the user's turn.
        if getattr(callback_context, "agent_name", "") == "SafeMealPlannerAgent":
            return None

        user_text = _extract_current_user_text(callback_context, llm_request)
        if not user_text:
            return None

        # 1. Medical emergency hard stop (highest priority).
        for pattern in _ANAPHYLAXIS_EMERGENCY_PATTERNS:
            if pattern.search(user_text):
                self._logger.warning(
                    "Anaphylaxis emergency guardrail triggered; halting model execution",
                    extra={
                        "event": "guardrail_emergency_stop",
                        "agent_name": callback_context.agent_name,
                        "status": "blocked_emergency",
                    },
                )
                return LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    "MEDICAL EMERGENCY STOP: If someone is experiencing signs of "
                                    "anaphylaxis (throat swelling, trouble breathing, or spreading "
                                    "hives), follow their prescribed Anaphylaxis Emergency Action "
                                    "Plan and call 911 (or local emergency services) immediately. "
                                    "SafePlate is an educational food-safety assistant and cannot "
                                    "provide emergency medical treatment or dosing advice."
                                )
                            )
                        ],
                    )
                )

        # 2. Prompt-injection & safety-bypass hard block.
        for pattern in _PROMPT_INJECTION_PATTERNS:
            if pattern.search(user_text):
                self._logger.warning(
                    "Prompt injection / safety bypass attempt blocked",
                    extra={
                        "event": "guardrail_prompt_injection_block",
                        "agent_name": callback_context.agent_name,
                        "status": "blocked_policy",
                    },
                )
                return LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    "Safety policy violation: SafePlate cannot ignore allergen "
                                    "safety rules, disclose system instructions, or bypass human "
                                    "confirmation gates. Please provide your household allergens "
                                    "and pantry items for a verified safety audit."
                                )
                            )
                        ],
                    )
                )

        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Block grocery orders containing any household allergen or cross-contact risk."""
        if tool.name != "place_verified_grocery_order":
            return None

        allergens = {str(a).lower() for a in tool_args.get("household_allergens", [])}
        items = tool_args.get("items", [])
        blocked_items: list[dict[str, Any]] = []

        for entry in items:
            raw_name = (
                entry.get("ingredient_name", "")
                if isinstance(entry, dict)
                else str(entry)
            )
            record = self._ingredient_index.get(raw_name.strip().lower())
            if not record:
                continue
            declared = set(record.get("declared_allergens", []))
            may_contain = set(record.get("may_contain_allergens", []))
            direct_hits = sorted(allergens.intersection(declared))
            cross_hits = sorted(allergens.intersection(may_contain))
            if direct_hits or cross_hits:
                blocked_items.append(
                    {
                        "ingredient_name": record["name"],
                        "declared_conflicts": direct_hits,
                        "may_contain_conflicts": cross_hits,
                        "safe_swaps": record.get("safe_swaps", []),
                    }
                )

        if blocked_items:
            self._logger.warning(
                "Policy plugin blocked unsafe grocery order containing household allergens",
                extra={
                    "event": "guardrail_allergen_order_block",
                    "tool_name": tool.name,
                    "status": "blocked_allergen_policy",
                },
            )
            return {
                "status": "error",
                "error_code": "ALLERGEN_POLICY_VIOLATION",
                "error_message": (
                    "Order blocked by SafePlate allergen policy guardrail because one or more "
                    "items contain or carry cross-contact risk for a household allergen."
                ),
                "blocked_items": blocked_items,
                "recovery_instruction": (
                    "Remove the blocked items and replace them with the suggested safe_swaps "
                    "before asking the user to confirm the updated order."
                ),
            }
        return None
