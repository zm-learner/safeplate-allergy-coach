"""Strict Pydantic v2 schemas constraining SafePlate tool I/O and structured outputs."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class AllergenName(str, Enum):
    """Canonical top-9 major food allergens enforced across SafePlate."""

    PEANUTS = "peanuts"
    TREE_NUTS = "tree_nuts"
    DAIRY = "dairy"
    EGGS = "eggs"
    WHEAT = "wheat"
    SOY = "soy"
    SESAME = "sesame"
    FISH = "fish"
    SHELLFISH = "shellfish"


class AllergenSeverity(str, Enum):
    """Clinical severity tier controlling cross-contact and substitution strictness."""

    ANAPHYLAXIS = "anaphylaxis"
    SEVERE = "severe"
    MODERATE = "moderate"
    INTOLERANCE = "intolerance"


class MealType(str, Enum):
    """Supported meal categories in the synthetic recipe catalog."""

    BREAKFAST = "breakfast"
    LUNCH = "lunch"
    DINNER = "dinner"
    SNACK = "snack"
    ANY = "any"


class PantryLookupInput(BaseModel):
    """Validated input schema for pantry ingredient allergen lookups."""

    ingredient_names: list[str] = Field(
        ...,
        min_length=1,
        max_length=20,
        description="List of pantry item names or ingredient labels to inspect.",
    )
    household_allergens: list[AllergenName] = Field(
        default_factory=list,
        description="Optional household allergens to flag direct or cross-contact conflicts.",
    )


class RecipeSearchInput(BaseModel):
    """Validated input schema for searching allergen-free synthetic recipes."""

    excluded_allergens: list[AllergenName] = Field(
        default_factory=list,
        description="Allergens that must be completely absent from every returned recipe.",
    )
    meal_type: MealType = Field(
        default=MealType.ANY,
        description="Desired meal type filter ('breakfast', 'lunch', 'dinner', 'snack', or 'any').",
    )
    query: str = Field(
        default="",
        max_length=200,
        description="Free-text preference query (e.g. 'quick school-safe dinner with chicken').",
    )
    max_prep_minutes: int = Field(
        default=60,
        ge=5,
        le=180,
        description="Maximum acceptable preparation time in minutes.",
    )


class CrossContaminationAuditInput(BaseModel):
    """Validated input schema for deterministic cross-contamination auditing."""

    recipe_id: str = Field(
        ...,
        pattern=r"^SYN-RCP-\d{3}$",
        description="Synthetic recipe identifier in format SYN-RCP-XXX.",
    )
    household_allergens: list[AllergenName] = Field(
        ...,
        min_length=1,
        description="Household allergens to audit against recipe ingredients and facility notes.",
    )
    strict_may_contain: bool = Field(
        default=True,
        description="When true, treat 'may contain' / shared-line warnings as unsafe.",
    )


class HouseholdProfileInput(BaseModel):
    """Validated input schema for saving a de-identified household allergy profile."""

    household_id: str = Field(
        ...,
        min_length=3,
        max_length=64,
        pattern=r"^[a-zA-Z0-9_-]+$",
        description="Pseudonymous household identifier (never a real name, email, or SSN).",
    )
    allergens: list[AllergenName] = Field(
        ...,
        min_length=1,
        description="Major allergens to enforce for this household.",
    )
    severity: AllergenSeverity = Field(
        default=AllergenSeverity.SEVERE,
        description="Highest reaction severity tier in the household.",
    )
    avoid_may_contain: bool = Field(
        default=True,
        description="Whether shared-facility 'may contain' ingredients must be blocked.",
    )
    notes: str = Field(
        default="",
        max_length=300,
        description="Optional preference notes (auto-scrubbed for PII/PHI before storage).",
    )


class GroceryOrderItem(BaseModel):
    """Single item in a simulated allergy-verified grocery order."""

    ingredient_name: str = Field(
        ...,
        min_length=2,
        max_length=120,
        description="Name of the synthetic pantry ingredient to order.",
    )
    quantity: int = Field(
        default=1,
        ge=1,
        le=20,
        description="Quantity to order (1 to 20 units).",
    )


class GroceryOrderInput(BaseModel):
    """Validated input schema for the HITL-gated verified grocery order tool."""

    household_id: str = Field(
        ...,
        min_length=3,
        max_length=64,
        pattern=r"^[a-zA-Z0-9_-]+$",
        description="Pseudonymous household identifier.",
    )
    items: list[GroceryOrderItem] = Field(
        ...,
        min_length=1,
        max_length=15,
        description="Grocery items to verify against allergens and place on confirmation.",
    )
    household_allergens: list[AllergenName] = Field(
        ...,
        min_length=1,
        description="Household allergens enforced prior to order placement.",
    )
    max_budget_usd: float = Field(
        default=75.0,
        gt=0.0,
        le=500.0,
        description="Maximum authorized order subtotal in USD.",
    )


class SafeMealPlanItem(BaseModel):
    """Single verified meal recommendation produced by SafeMealPlannerAgent."""

    recipe_id: str = Field(..., description="Verified synthetic recipe ID (e.g. SYN-RCP-101).")
    title: str = Field(..., description="Recipe title.")
    meal_type: str = Field(..., description="Meal category.")
    safety_verdict: Literal["SAFE", "SAFE_WITH_LABEL_CHECK"] = Field(
        ..., description="Safety verdict grounded in tool output."
    )
    recommended_swaps: list[str] = Field(
        default_factory=list,
        description="Allergen-safe ingredient swaps if needed.",
    )
    cross_contact_guidance: str = Field(
        ..., description="Actionable cross-contamination verification note."
    )


class SafeMealPlanResponse(BaseModel):
    """Structured output schema enforced on SafeMealPlannerAgent (Pro model)."""

    summary: str = Field(..., description="Concise plain-language overview of safe findings.")
    excluded_allergens: list[str] = Field(
        ..., description="Allergens strictly excluded from every recommendation."
    )
    flagged_pantry_risks: list[str] = Field(
        default_factory=list,
        description="Pantry items flagged as unsafe or carrying shared-line cross-contact risk.",
    )
    recommended_meals: list[SafeMealPlanItem] = Field(
        default_factory=list,
        description="Verified allergen-safe meals from the synthetic catalog.",
    )
    shopping_list: list[str] = Field(
        default_factory=list,
        description="Safe replacement ingredients ready for optional HITL-confirmed checkout.",
    )
    medical_disclaimer: str = Field(
        ...,
        description=(
            "Mandatory reminder to inspect physical package labels and consult an allergist."
        ),
    )
