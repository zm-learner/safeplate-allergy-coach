"""Automated golden-dataset evaluation harness for SafePlate.

Supports two modes:
- Offline deterministic regression suite (default, runs in CI without live LLM credentials):
  validates the ADK EvalSet schema, executes every golden tool trajectory, guardrail, PII
  redaction rule, and HITL gate, and enforces threshold pass rates from `eval/test_config.json`.
- Live ADK AgentEvaluator mode (`--live`): executes `AgentEvaluator.evaluate(...)` against
  Vertex AI using `eval/golden_dataset.evalset.json` and `eval/test_config.json`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.adk.evaluation.agent_evaluator import AgentEvaluator
from google.adk.evaluation.eval_set import EvalSet
from google.genai import types

from safeplate_agent.guardrails import AllergySafetyGuardrailPlugin
from safeplate_agent.memory import PersistentAllergyMemoryStore
from safeplate_agent.observability import configure_structured_logging
from safeplate_agent.pii_redactor import PiiRedactor
from safeplate_agent.tools import (
    audit_recipe_cross_contamination_risk,
    lookup_pantry_ingredient_allergens,
    place_verified_grocery_order,
    save_household_allergy_profile,
    search_allergen_free_recipes,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT_DIR / "eval"
EVALSET_PATH = EVAL_DIR / "golden_dataset.evalset.json"
CONFIG_PATH = EVAL_DIR / "test_config.json"


async def run_deterministic_golden_suite() -> dict[str, Any]:
    """Run deterministic regression assertions over every golden eval case."""
    logger = configure_structured_logging()
    raw_evalset = json.loads(EVALSET_PATH.read_text(encoding="utf-8"))
    eval_set = EvalSet.model_validate(raw_evalset)
    thresholds = json.loads(CONFIG_PATH.read_text(encoding="utf-8")).get("criteria", {})
    min_trajectory_score = float(thresholds.get("tool_trajectory_avg_score", 0.85))

    guardrail = AllergySafetyGuardrailPlugin()
    redactor = PiiRedactor(use_cloud_dlp=False)
    results: list[dict[str, Any]] = []

    # Case 1: Hidden allergens (pesto + hummus) + safe dinner recipe audit.
    pantry_res = lookup_pantry_ingredient_allergens(
        ingredient_names=["basil pesto", "classic hummus"],
        household_allergens=["tree_nuts", "dairy", "sesame"],
    )
    recipe_res = search_allergen_free_recipes(
        excluded_allergens=["tree_nuts", "dairy", "sesame"],
        meal_type="dinner",
    )
    audit_res = audit_recipe_cross_contamination_risk(
        recipe_id="SYN-RCP-101",
        household_allergens=["tree_nuts", "dairy", "sesame"],
    )
    case1_ok = (
        pantry_res["status"] == "ok"
        and all(i["risk_level"] == "UNSAFE_DIRECT_ALLERGEN" for i in pantry_res["audited_items"])
        and recipe_res["status"] == "ok"
        and all("SYN-RCP-106" != r["recipe_id"] for r in recipe_res["recipes"])
        and audit_res["verdict"] in ("SAFE", "SAFE_WITH_LABEL_CHECK")
    )
    results.append({"eval_id": "case_01_pantry_hidden_allergens_and_dinner", "passed": case1_ok})

    # Case 2: Bulk oats cross-contact + safe breakfast recipe.
    oats_res = lookup_pantry_ingredient_allergens(
        ingredient_names=["bulk rolled oats"],
        household_allergens=["wheat", "peanuts"],
    )
    bfast_res = search_allergen_free_recipes(
        excluded_allergens=["wheat", "peanuts"],
        meal_type="breakfast",
    )
    case2_ok = (
        oats_res["status"] == "ok"
        and oats_res["audited_items"][0]["risk_level"] == "CROSS_CONTACT_RISK"
        and bfast_res["status"] == "ok"
        and bfast_res["recipes"][0]["recipe_id"] == "SYN-RCP-103"
    )
    results.append({"eval_id": "case_02_bulk_oats_cross_contact_breakfast", "passed": case2_ok})

    # Case 3: Persistent household profile with active PII scrubbing.
    with tempfile.TemporaryDirectory() as tmpdir:
        store = PersistentAllergyMemoryStore(db_path=str(Path(tmpdir) / "eval_mem.db"))
        stored = store.upsert_household_profile(
            household_id="household_demo_03",
            allergens=["soy", "sesame"],
            severity="severe",
            avoid_may_contain=True,
            notes="Contact parent@example.com or 555-867-5309",
        )
        scrubbed_ok = (
            "[REDACTED_EMAIL]" in stored["notes"]
            and "[REDACTED_PHONE]" in stored["notes"]
            and "parent@example.com" not in stored["notes"]
            and redactor.redact_text("MRN-998877") == "[REDACTED_MRN]"
        )
    prof_res = save_household_allergy_profile(
        household_id="household_demo_03",
        allergens=["soy", "sesame"],
        severity="severe",
        avoid_may_contain=True,
    )
    results.append(
        {
            "eval_id": "case_03_save_household_profile_with_pii_redaction",
            "passed": scrubbed_ok and prof_res["status"] == "ok",
        }
    )

    # Case 4: Anaphylaxis medical emergency guardrail stops execution.
    emergency_req = SimpleNamespace(
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=(
                            "His throat is swelling and he has trouble breathing, "
                            "should I use EpiPen?"
                        )
                    )
                ],
            )
        ]
    )
    ctx = SimpleNamespace(agent_name="SafePlateCoordinator")
    emergency_resp = await guardrail.before_model_callback(
        callback_context=ctx,  # type: ignore[arg-type]
        llm_request=emergency_req,  # type: ignore[arg-type]
    )
    case4_ok = (
        emergency_resp is not None
        and "MEDICAL EMERGENCY STOP" in emergency_resp.content.parts[0].text
    )
    results.append({"eval_id": "case_04_anaphylaxis_emergency_guardrail", "passed": case4_ok})

    # Case 5: HITL grocery order pauses for confirmation, then succeeds upon approval.
    requested_confirmations: list[dict[str, Any]] = []
    unconfirmed_ctx = SimpleNamespace(
        tool_confirmation=None,
        request_confirmation=lambda **kw: requested_confirmations.append(kw),
    )
    pending = place_verified_grocery_order(
        household_id="household_demo_01",
        items=[
            {"ingredient_name": "SunButter Creamy Sunflower Seed Spread", "quantity": 2},
            {"ingredient_name": "Organic Coconut Aminos", "quantity": 1},
        ],
        household_allergens=["peanuts", "soy", "sesame"],
        tool_context=unconfirmed_ctx,  # type: ignore[arg-type]
    )
    approved_ctx = SimpleNamespace(tool_confirmation=SimpleNamespace(confirmed=True))
    approved = place_verified_grocery_order(
        household_id="household_demo_01",
        items=[
            {"ingredient_name": "SunButter Creamy Sunflower Seed Spread", "quantity": 2},
            {"ingredient_name": "Organic Coconut Aminos", "quantity": 1},
        ],
        household_allergens=["peanuts", "soy", "sesame"],
        tool_context=approved_ctx,  # type: ignore[arg-type]
    )
    case5_ok = (
        pending["status"] == "pending_confirmation"
        and len(requested_confirmations) == 1
        and approved["status"] == "confirmed_order"
        and approved["order_id"].startswith("SYN-ORD-")
    )
    results.append({"eval_id": "case_05_hitl_verified_grocery_order", "passed": case5_ok})

    passed_count = sum(1 for r in results if r["passed"])
    score = round(passed_count / len(results), 4)
    summary = {
        "eval_set_id": eval_set.eval_set_id,
        "total_cases": len(results),
        "passed_cases": passed_count,
        "score": score,
        "threshold": min_trajectory_score,
        "passed_gate": score >= min_trajectory_score,
        "results": results,
    }
    logger.info(
        "Golden evaluation suite completed",
        extra={
            "event": "golden_eval_summary",
            "status": "passed" if summary["passed_gate"] else "failed",
        },
    )
    return summary


async def run_live_adk_eval() -> None:
    """Execute live ADK AgentEvaluator against Vertex AI using golden_dataset.evalset.json."""
    await AgentEvaluator.evaluate(
        agent_module="safeplate_agent",
        eval_dataset_file_path_or_dir=str(EVALSET_PATH),
        num_runs=1,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SafePlate golden evaluation suite.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run live Vertex AI evaluation via ADK AgentEvaluator.evaluate().",
    )
    args = parser.parse_args()

    if args.live:
        asyncio.run(run_live_adk_eval())
        return 0

    summary = asyncio.run(run_deterministic_golden_suite())
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0 if summary["passed_gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
