"""Domain-specific ADK tools with strict Pydantic validation, guided errors, and HITL stops."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from google.adk.tools import FunctionTool
from google.adk.tools.tool_context import ToolContext
from pydantic import ValidationError

from safeplate_agent.config import access_secret_from_manager, get_settings
from safeplate_agent.memory import get_memory_store
from safeplate_agent.observability import (
    configure_distributed_tracing,
    configure_structured_logging,
)
from safeplate_agent.schemas import (
    AllergenName,
    CrossContaminationAuditInput,
    GroceryOrderInput,
    HouseholdProfileInput,
    PantryLookupInput,
    RecipeSearchInput,
)


def _load_catalog() -> dict[str, Any]:
    return json.loads(Path(get_settings().catalog_path).read_text(encoding="utf-8"))


def _guided_validation_error(tool_name: str, exc: ValidationError) -> dict[str, Any]:
    valid_allergens = [a.value for a in AllergenName]
    return {
        "status": "error",
        "error_code": "INVALID_TOOL_INPUT",
        "error_message": f"{tool_name} received invalid arguments: {exc.errors()}",
        "recovery_instruction": (
            "Correct the invalid field(s) and try again. Valid top-9 allergen values are: "
            f"{', '.join(valid_allergens)}."
        ),
    }


def lookup_pantry_ingredient_allergens(
    ingredient_names: list[str],
    household_allergens: list[str] | None = None,
) -> dict[str, Any]:
    """Inspect synthetic pantry ingredients for declared allergens and cross-contact risks.

    Use this tool whenever a user mentions pantry staples, sauces, snacks, or packaged foods
    and wants to verify whether they are safe for specific food allergies.

    Args:
        ingredient_names: One or more pantry item or ingredient names to look up (e.g.
            ["basil pesto", "bulk oats", "hummus"]).
        household_allergens: Optional list of top-9 household allergens to highlight conflicts
            against (valid values: peanuts, tree_nuts, dairy, eggs, wheat, soy, sesame, fish,
            shellfish).

    Returns:
        A dictionary with keys:
        - status: "ok" or "error".
        - audited_items: Per-item allergen findings, risk_level ("SAFE", "CROSS_CONTACT_RISK",
          or "UNSAFE_DIRECT_ALLERGEN"), facility notes, and safe_swaps.
        - unknown_items: Items not found in the synthetic pantry catalog, with a recovery hint.
    """
    tracer = configure_distributed_tracing()
    with tracer.start_as_current_span("safeplate.tool_impl.lookup_pantry_ingredient_allergens"):
        try:
            validated = PantryLookupInput(
                ingredient_names=ingredient_names,
                household_allergens=household_allergens or [],
            )
        except ValidationError as exc:
            return _guided_validation_error("lookup_pantry_ingredient_allergens", exc)

        catalog = _load_catalog()
        index: dict[str, dict[str, Any]] = {}
        for item in catalog.get("pantry_ingredients", []):
            index[item["name"].lower()] = item
            for alias in item.get("aliases", []):
                index[alias.lower()] = item

        target_allergens = {a.value for a in validated.household_allergens}
        audited: list[dict[str, Any]] = []
        unknown: list[str] = []

        for raw_name in validated.ingredient_names:
            key = raw_name.strip().lower()
            record = index.get(key)
            if record is None:
                # Partial substring fallback before marking unknown.
                record = next(
                    (val for name_k, val in index.items() if key in name_k or name_k in key),
                    None,
                )
            if record is None:
                unknown.append(raw_name)
                continue

            declared = record.get("declared_allergens", [])
            may_contain = record.get("may_contain_allergens", [])
            direct_conflicts = sorted(target_allergens.intersection(declared))
            cross_conflicts = sorted(target_allergens.intersection(may_contain))

            if direct_conflicts:
                risk_level = "UNSAFE_DIRECT_ALLERGEN"
            elif cross_conflicts:
                risk_level = "CROSS_CONTACT_RISK"
            else:
                risk_level = "SAFE"

            audited.append(
                {
                    "ingredient_id": record["ingredient_id"],
                    "name": record["name"],
                    "declared_allergens": declared,
                    "may_contain_allergens": may_contain,
                    "direct_conflicts": direct_conflicts,
                    "cross_contact_conflicts": cross_conflicts,
                    "risk_level": risk_level,
                    "facility_notes": record["facility_notes"],
                    "safe_swaps": record.get("safe_swaps", []),
                }
            )

        if not audited and unknown:
            known_samples = [i["name"] for i in catalog.get("pantry_ingredients", [])[:6]]
            return {
                "status": "error",
                "error_code": "INGREDIENTS_NOT_FOUND",
                "error_message": (
                    f"None of the requested items were found in the catalog: {unknown}"
                ),
                "recovery_instruction": (
                    "Ask the user to verify the ingredient label or choose from catalog items "
                    f"such as: {', '.join(known_samples)}."
                ),
            }

        return {
            "status": "ok",
            "audited_items": audited,
            "unknown_items": unknown,
            "recovery_instruction": (
                f"Remind the user to manually read physical labels for uncataloged items: {unknown}"
                if unknown
                else ""
            ),
        }


def search_allergen_free_recipes(
    excluded_allergens: list[str],
    meal_type: str = "any",
    query: str = "",
    max_prep_minutes: int = 60,
) -> dict[str, Any]:
    """Search the persistent vector-indexed synthetic recipe catalog excluding household allergens.

    Use this tool to find safe candidate recipes matching meal type, prep time, and taste
    preferences while strictly filtering out every excluded allergen.

    Args:
        excluded_allergens: List of top-9 allergens that must be completely absent from every
            returned recipe (e.g. ["peanuts", "sesame", "dairy"]).
        meal_type: Desired meal category ("breakfast", "lunch", "dinner", "snack", or "any").
        query: Free-text description of preferred flavors, ingredients, or occasion (e.g.
            "quick school-safe dinner").
        max_prep_minutes: Maximum allowed preparation time in minutes (5 to 180).

    Returns:
        A dictionary with keys:
        - status: "ok" or "error".
        - recipes: Ranked list of matching synthetic recipes with recipe_id, title,
          prep_minutes, ingredients, cross_contact_notes, and relevance_score.
        - total_matches: Integer count of safe recipes found.
    """
    tracer = configure_distributed_tracing()
    with tracer.start_as_current_span("safeplate.tool_impl.search_allergen_free_recipes"):
        try:
            validated = RecipeSearchInput(
                excluded_allergens=excluded_allergens,
                meal_type=meal_type,
                query=query,
                max_prep_minutes=max_prep_minutes,
            )
        except ValidationError as exc:
            return _guided_validation_error("search_allergen_free_recipes", exc)

        store = get_memory_store()
        matches = store.semantic_search_recipes(
            excluded_allergens=[a.value for a in validated.excluded_allergens],
            meal_type=validated.meal_type.value,
            query=validated.query,
            max_prep_minutes=validated.max_prep_minutes,
        )
        if not matches:
            return {
                "status": "error",
                "error_code": "NO_MATCHING_SAFE_RECIPES",
                "error_message": (
                    f"No safe recipes matched meal_type='{validated.meal_type.value}' within "
                    f"{validated.max_prep_minutes} minutes."
                ),
                "recovery_instruction": (
                    "Try again with meal_type='any' or increase max_prep_minutes up to 60 "
                    "to widen the safe recipe results."
                ),
            }
        return {
            "status": "ok",
            "total_matches": len(matches),
            "recipes": matches,
        }


def audit_recipe_cross_contamination_risk(
    recipe_id: str,
    household_allergens: list[str],
    strict_may_contain: bool = True,
) -> dict[str, Any]:
    """Perform a deterministic ingredient and cross-contamination safety audit on a recipe.

    Use this tool after selecting a candidate recipe to verify every ingredient against
    declared allergens and shared-equipment warnings before recommending it to a family.

    Args:
        recipe_id: Synthetic recipe ID in the exact format SYN-RCP-XXX (e.g. "SYN-RCP-101").
        household_allergens: One or more top-9 household allergens to audit against.
        strict_may_contain: When True, flag shared-facility "may contain" risks as unsafe
            rather than acceptable.

    Returns:
        A dictionary with keys:
        - status: "ok" or "error".
        - recipe_id: Audited synthetic recipe identifier.
        - verdict: "SAFE", "SAFE_WITH_LABEL_CHECK", or "UNSAFE".
        - direct_conflicts: List of direct allergen violations found.
        - cross_contact_warnings: List of facility/ingredient cross-contact warnings.
        - cross_contact_notes: Recipe-level preparation safety guidance.
    """
    tracer = configure_distributed_tracing()
    with tracer.start_as_current_span("safeplate.tool_impl.audit_recipe_cross_contamination_risk"):
        try:
            validated = CrossContaminationAuditInput(
                recipe_id=recipe_id,
                household_allergens=household_allergens,
                strict_may_contain=strict_may_contain,
            )
        except ValidationError as exc:
            return _guided_validation_error("audit_recipe_cross_contamination_risk", exc)

        catalog = _load_catalog()
        recipe = next(
            (r for r in catalog.get("recipes", []) if r["recipe_id"] == validated.recipe_id),
            None,
        )
        if recipe is None:
            valid_ids = [r["recipe_id"] for r in catalog.get("recipes", [])]
            return {
                "status": "error",
                "error_code": "RECIPE_NOT_FOUND",
                "error_message": (
                    f"Recipe ID '{validated.recipe_id}' does not exist in the catalog."
                ),
                "recovery_instruction": (
                    "Call search_allergen_free_recipes first and choose a valid recipe_id. "
                    f"Valid options are: {', '.join(valid_ids)}."
                ),
            }

        target = {a.value for a in validated.household_allergens}
        direct = sorted(target.intersection(recipe.get("allergens_present", [])))

        pantry_index = {
            item["name"].lower(): item for item in catalog.get("pantry_ingredients", [])
        }
        cross_warnings: list[str] = []
        for ing in recipe.get("ingredients", []):
            match = pantry_index.get(ing.lower())
            if not match:
                continue
            direct_ing = target.intersection(match.get("declared_allergens", []))
            if direct_ing:
                direct.extend(sorted(direct_ing))
            may_hits = sorted(target.intersection(match.get("may_contain_allergens", [])))
            if may_hits:
                cross_warnings.append(
                    f"{match['name']} carries 'may contain' risk for {', '.join(may_hits)}."
                )

        direct = sorted(set(direct))
        if direct:
            verdict = "UNSAFE"
        elif cross_warnings and validated.strict_may_contain:
            verdict = "UNSAFE"
        elif cross_warnings or recipe.get("cross_contact_notes"):
            verdict = "SAFE_WITH_LABEL_CHECK"
        else:
            verdict = "SAFE"

        return {
            "status": "ok",
            "recipe_id": recipe["recipe_id"],
            "title": recipe["title"],
            "verdict": verdict,
            "direct_conflicts": direct,
            "cross_contact_warnings": cross_warnings,
            "cross_contact_notes": recipe.get("cross_contact_notes", ""),
        }


def save_household_allergy_profile(
    household_id: str,
    allergens: list[str],
    severity: str = "severe",
    avoid_may_contain: bool = True,
    notes: str = "",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Persist a de-identified household allergy profile to the persistent SQLite memory store.

    Use this tool when a family states their food allergies, reaction severity, or shared-line
    preferences so future turns and sessions automatically respect those safety constraints.

    Args:
        household_id: Pseudonymous household identifier containing only letters, digits,
            hyphens, or underscores (e.g. "household_demo_01"). Never pass a real name or email.
        allergens: One or more top-9 food allergens to enforce for this household.
        severity: Highest severity tier ("anaphylaxis", "severe", "moderate", or "intolerance").
        avoid_may_contain: Whether shared-equipment "may contain" items must be rejected.
        notes: Optional preference notes (automatically scrubbed for PHI/PII before storage).
        tool_context: Optional ADK ToolContext used to mirror the profile into session state.

    Returns:
        A dictionary with keys:
        - status: "ok" or "error".
        - profile: Stored de-identified household profile with updated_at timestamp.
    """
    tracer = configure_distributed_tracing()
    with tracer.start_as_current_span("safeplate.tool_impl.save_household_allergy_profile"):
        try:
            validated = HouseholdProfileInput(
                household_id=household_id,
                allergens=allergens,
                severity=severity,
                avoid_may_contain=avoid_may_contain,
                notes=notes,
            )
        except ValidationError as exc:
            return _guided_validation_error("save_household_allergy_profile", exc)

        store = get_memory_store()
        profile = store.upsert_household_profile(
            household_id=validated.household_id,
            allergens=[a.value for a in validated.allergens],
            severity=validated.severity.value,
            avoid_may_contain=validated.avoid_may_contain,
            notes=validated.notes,
        )
        if tool_context is not None:
            tool_context.state["household_profile"] = profile

        return {"status": "ok", "profile": profile}


def place_verified_grocery_order(
    household_id: str,
    items: list[dict[str, Any]],
    household_allergens: list[str],
    max_budget_usd: float = 75.0,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Place a simulated allergy-verified grocery replacement order after explicit human approval.

    This is a high-stakes financial and food-safety action guarded by BOTH a deterministic
    severe-allergen policy check AND mandatory Human-in-the-Loop (HITL) confirmation.

    Args:
        household_id: Pseudonymous household identifier (e.g. "household_demo_01").
        items: List of item dicts each containing `ingredient_name` (str) and `quantity` (int).
        household_allergens: Top-9 household allergens verified prior to checkout.
        max_budget_usd: Maximum authorized subtotal in USD (must be between 0.01 and 500.0).
        tool_context: ADK ToolContext carrying Human-in-the-Loop confirmation state.

    Returns:
        A dictionary with keys:
        - status: "confirmed_order", "pending_confirmation", "rejected", or "error".
        - order_id: Synthetic order ID when approved and placed.
        - subtotal_usd: Total simulated cost in USD.
        - auth_source: Indicates Secret Manager / ADC token resolution without exposing secrets.
    """
    logger = configure_structured_logging()
    tracer = configure_distributed_tracing()
    with tracer.start_as_current_span("safeplate.tool_impl.place_verified_grocery_order"):
        try:
            validated = GroceryOrderInput(
                household_id=household_id,
                items=items,
                household_allergens=household_allergens,
                max_budget_usd=max_budget_usd,
            )
        except ValidationError as exc:
            return _guided_validation_error("place_verified_grocery_order", exc)

        catalog = _load_catalog()
        index: dict[str, dict[str, Any]] = {}
        for item in catalog.get("pantry_ingredients", []):
            index[item["name"].lower()] = item
            for alias in item.get("aliases", []):
                index[alias.lower()] = item

        target = {a.value for a in validated.household_allergens}
        line_items: list[dict[str, Any]] = []
        subtotal = 0.0

        for req_item in validated.items:
            record = index.get(req_item.ingredient_name.strip().lower())
            if record is None:
                return {
                    "status": "error",
                    "error_code": "UNKNOWN_GROCERY_ITEM",
                    "error_message": (
                        f"Grocery item '{req_item.ingredient_name}' is not in catalog."
                    ),
                    "recovery_instruction": (
                        "Call lookup_pantry_ingredient_allergens first to select verified "
                        "catalog items before placing a grocery order."
                    ),
                }
            conflicts = target.intersection(
                set(record.get("declared_allergens", []))
                | set(record.get("may_contain_allergens", []))
            )
            if conflicts:
                return {
                    "status": "error",
                    "error_code": "UNSAFE_ORDER_ITEM",
                    "error_message": (
                        f"Refused to order '{record['name']}' due to conflict with "
                        f"{sorted(conflicts)}."
                    ),
                    "recovery_instruction": (
                        f"Replace '{record['name']}' with a verified safe swap: "
                        f"{record.get('safe_swaps', ['none listed'])}."
                    ),
                }
            line_total = round(float(record["unit_price_usd"]) * req_item.quantity, 2)
            subtotal = round(subtotal + line_total, 2)
            line_items.append(
                {
                    "ingredient_id": record["ingredient_id"],
                    "name": record["name"],
                    "quantity": req_item.quantity,
                    "line_total_usd": line_total,
                }
            )

        if subtotal > validated.max_budget_usd:
            return {
                "status": "error",
                "error_code": "BUDGET_EXCEEDED",
                "error_message": (
                    f"Order subtotal (${subtotal:.2f}) exceeds max_budget_usd "
                    f"(${validated.max_budget_usd:.2f})."
                ),
                "recovery_instruction": (
                    "Ask the user whether to lower item quantities or raise max_budget_usd "
                    "before retrying checkout."
                ),
            }

        # Explicit Human-in-the-Loop confirmation enforcement.
        if tool_context is not None:
            confirmation = getattr(tool_context, "tool_confirmation", None)
            if confirmation is None:
                tool_context.request_confirmation(
                    hint=(
                        f"Approve allergy-verified grocery order totaling ${subtotal:.2f} "
                        f"for household '{validated.household_id}'?"
                    ),
                    payload={
                        "household_id": validated.household_id,
                        "line_items": line_items,
                        "subtotal_usd": subtotal,
                    },
                )
                return {
                    "status": "pending_confirmation",
                    "message": (
                        f"Awaiting explicit human approval for ${subtotal:.2f} grocery order."
                    ),
                    "subtotal_usd": subtotal,
                    "line_items": line_items,
                }
            if not getattr(confirmation, "confirmed", False):
                return {
                    "status": "rejected",
                    "message": "Grocery order canceled because the user did not approve it.",
                    "subtotal_usd": subtotal,
                }

        # Resolve simulated checkout webhook token strictly via Secret Manager / ADC.
        secret_name = get_settings().grocery_api_secret_name
        token = access_secret_from_manager(secret_name)
        auth_source = "secret_manager" if token else "synthetic_sandbox_no_secret"
        order_id = f"SYN-ORD-{uuid.uuid4().hex[:8].upper()}"

        logger.info(
            "Allergy-verified grocery order placed after HITL approval",
            extra={
                "event": "grocery_order_confirmed",
                "tool_name": "place_verified_grocery_order",
                "status": "confirmed_order",
            },
        )
        return {
            "status": "confirmed_order",
            "order_id": order_id,
            "household_id": validated.household_id,
            "line_items": line_items,
            "subtotal_usd": subtotal,
            "allergens_verified_absent": sorted(target),
            "auth_source": auth_source,
            "disclaimer": "Simulated synthetic order — verify physical labels upon delivery.",
        }


def approve_safe_meal_plan(
    approval_summary: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Approve a safety-audited meal plan and terminate the refinement critic loop.

    Call this tool ONLY after verifying zero excluded allergens, explicit cross-contact
    warnings, valid SYN-RCP-XXX recipe IDs, and a mandatory physical-label disclaimer.

    Args:
        approval_summary: Brief verification summary confirming all four safety checks passed.
        tool_context: ADK ToolContext used to escalate and exit the LoopAgent.

    Returns:
        A dictionary confirming loop approval and escalation status.
    """
    try:
        cleaned = approval_summary.strip()
        if not cleaned:
            return {
                "status": "error",
                "error_code": "EMPTY_APPROVAL_SUMMARY",
                "error_message": "approval_summary cannot be empty.",
                "recovery_instruction": (
                    "Provide a concise summary confirming all four safety checks passed, "
                    "then call approve_safe_meal_plan again."
                ),
            }
        if tool_context is not None:
            tool_context.actions.escalate = True
        return {
            "status": "approved",
            "approval_summary": cleaned,
        }
    except Exception as exc:
        return {
            "status": "error",
            "error_code": "APPROVAL_FAILED",
            "error_message": f"Failed to record approval: {exc}",
            "recovery_instruction": "Retry approve_safe_meal_plan with a plain-text summary.",
        }


# Explicit HITL FunctionTool wrapper requiring human confirmation before execution.
place_verified_grocery_order_tool = FunctionTool(
    place_verified_grocery_order,
    require_confirmation=True,
)
