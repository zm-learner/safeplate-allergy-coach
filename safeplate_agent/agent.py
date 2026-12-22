"""SafePlate multi-agent ADK topology with compaction, guardrails, observability, and HITL."""

from __future__ import annotations

from google.adk.agents import LlmAgent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps.app import App, EventsCompactionConfig, ResumabilityConfig
from google.adk.plugins.reflect_retry_tool_plugin import ReflectAndRetryToolPlugin
from google.adk.tools import FunctionTool
from google.genai import types

from safeplate_agent.config import Settings, get_settings
from safeplate_agent.guardrails import AllergySafetyGuardrailPlugin, build_safety_settings
from safeplate_agent.memory import AsyncMemoryConsolidationPlugin
from safeplate_agent.observability import (
    ObservabilityPlugin,
    configure_distributed_tracing,
    configure_structured_logging,
)
from safeplate_agent.prompts import (
    ALLERGEN_SAFETY_CRITIC_INSTRUCTION,
    COORDINATOR_INSTRUCTION,
    GLOBAL_SAFETY_CONSTITUTION,
    GROCERY_CHECKOUT_INSTRUCTION,
    INGREDIENT_SAFETY_INSTRUCTION,
    RECIPE_FINDER_INSTRUCTION,
    SAFE_MEAL_PLANNER_INSTRUCTION,
)
from safeplate_agent.schemas import SafeMealPlanResponse
from safeplate_agent.tools import (
    approve_safe_meal_plan,
    audit_recipe_cross_contamination_risk,
    lookup_pantry_ingredient_allergens,
    place_verified_grocery_order,
    save_household_allergy_profile,
    search_allergen_free_recipes,
)


def _content_config(temperature: float = 0.2) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        temperature=temperature,
        safety_settings=build_safety_settings(),
    )


def build_safeplate_app(settings: Settings | None = None) -> tuple[LlmAgent, App]:
    """Build the wired SafePlate multi-agent graph and ADK App container."""
    cfg = settings or get_settings()
    configure_structured_logging(
        level=cfg.log_level,
        enable_cloud_logging=cfg.enable_cloud_logging,
    )
    configure_distributed_tracing(enable_cloud_trace=cfg.enable_cloud_trace)

    # 1. Parallel specialist fan-out (Gemini Flash for fast parallel tool calls).
    ingredient_safety_agent = LlmAgent(
        name="IngredientSafetyAgent",
        model=cfg.flash_model,
        description=(
            "Audits pantry items for declared allergens, shared-line risks, and safe swaps."
        ),
        instruction=INGREDIENT_SAFETY_INSTRUCTION,
        tools=[lookup_pantry_ingredient_allergens],
        output_key="pantry_audit_summary",
        generate_content_config=_content_config(temperature=0.1),
    )

    recipe_finder_agent = LlmAgent(
        name="RecipeFinderAgent",
        model=cfg.flash_model,
        description=(
            "Searches allergen-free synthetic recipes and audits cross-contamination risks."
        ),
        instruction=RECIPE_FINDER_INSTRUCTION,
        tools=[search_allergen_free_recipes, audit_recipe_cross_contamination_risk],
        output_key="candidate_recipes_summary",
        generate_content_config=_content_config(temperature=0.1),
    )

    pantry_audit_parallel = ParallelAgent(
        name="PantryAuditAndRecipeFanOut",
        description="Runs pantry allergen auditing and allergen-free recipe search in parallel.",
        sub_agents=[ingredient_safety_agent, recipe_finder_agent],
    )

    # 2. Pro synthesis + Flash self-evaluation critic loop.
    safe_meal_planner_agent = LlmAgent(
        name="SafeMealPlannerAgent",
        model=cfg.pro_model,
        description=(
            "Synthesizes structured multi-allergen meal plans and swap guidance using Gemini Pro."
        ),
        instruction=SAFE_MEAL_PLANNER_INSTRUCTION,
        include_contents="none",
        output_schema=SafeMealPlanResponse,
        output_key="draft_meal_plan",
        generate_content_config=_content_config(temperature=0.2),
    )

    allergen_safety_critic_agent = LlmAgent(
        name="AllergenSafetyCriticAgent",
        model=cfg.flash_model,
        description="Self-evaluation safety critic gating the Pro meal plan before delivery.",
        instruction=ALLERGEN_SAFETY_CRITIC_INSTRUCTION,
        include_contents="none",
        tools=[approve_safe_meal_plan],
        output_key="critic_feedback",
        generate_content_config=_content_config(temperature=0.0),
    )

    meal_plan_refinement_loop = LoopAgent(
        name="MealPlanRefinementLoop",
        description="Iteratively refines and safety-verifies the structured meal plan.",
        sub_agents=[safe_meal_planner_agent, allergen_safety_critic_agent],
        max_iterations=2,
    )

    pantry_and_recipe_pipeline = SequentialAgent(
        name="PantryAndRecipePipeline",
        description=(
            "End-to-end sequential workflow: parallel pantry/recipe specialists followed by "
            "Pro meal-plan synthesis and Flash safety critique."
        ),
        sub_agents=[pantry_audit_parallel, meal_plan_refinement_loop],
    )

    # 3. High-stakes HITL checkout specialist (Flash + code-level allergen policy + confirmation).
    grocery_checkout_agent = LlmAgent(
        name="GroceryCheckoutAgent",
        model=cfg.flash_model,
        description=(
            "Places allergy-verified replacement grocery orders after explicit HITL approval."
        ),
        instruction=GROCERY_CHECKOUT_INSTRUCTION,
        tools=[
            FunctionTool(place_verified_grocery_order, require_confirmation=True),
            lookup_pantry_ingredient_allergens,
        ],
        generate_content_config=_content_config(temperature=0.1),
    )

    # 4. Root coordinator routing between profile memory, safety pipeline, and HITL checkout.
    coordinator = LlmAgent(
        name="SafePlateCoordinator",
        model=cfg.flash_model,
        description="Root coordinator for SafePlate Allergy-Safe Pantry & Meal Safety Coach.",
        global_instruction=GLOBAL_SAFETY_CONSTITUTION,
        instruction=COORDINATOR_INSTRUCTION,
        tools=[save_household_allergy_profile],
        sub_agents=[pantry_and_recipe_pipeline, grocery_checkout_agent],
        generate_content_config=_content_config(temperature=0.2),
    )

    # 5. ADK App container wiring compaction, context caching, resumability (HITL), and plugins.
    adk_app = App(
        name=cfg.app_name,
        root_agent=coordinator,
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=4,
            overlap_size=1,
        ),
        context_cache_config=ContextCacheConfig(
            min_tokens=1024,
            ttl_seconds=1800,
            cache_intervals=10,
        ),
        resumability_config=ResumabilityConfig(is_resumable=True),
        plugins=[
            AllergySafetyGuardrailPlugin(),
            ObservabilityPlugin(),
            AsyncMemoryConsolidationPlugin(),
            ReflectAndRetryToolPlugin(
                max_retries=2,
                throw_exception_if_retry_exceeded=False,
            ),
        ],
    )
    return coordinator, adk_app


root_agent, app = build_safeplate_app()
