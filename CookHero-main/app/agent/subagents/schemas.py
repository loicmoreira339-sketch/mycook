"""Schemas and lightweight validation for subagent outputs."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, ValidationError


class MealPlanResearchResult(BaseModel):
    result_type: str
    summary: str | None = None
    assumptions: list[Any] = Field(default_factory=list)
    draft_plan: list[Any] = Field(default_factory=list)
    shopping_list: list[Any] = Field(default_factory=list)
    nutrition_notes: list[Any] = Field(default_factory=list)
    risks: list[Any] = Field(default_factory=list)
    open_questions: list[Any] = Field(default_factory=list)
    memory_candidates: list[Any] = Field(default_factory=list)


class DietHistoryAuditResult(BaseModel):
    result_type: str
    period: dict[str, Any] | None = None
    summary: str | None = None
    patterns: list[Any] = Field(default_factory=list)
    recommendations: list[Any] = Field(default_factory=list)
    data_quality: dict[str, Any] | None = None
    memory_candidates: list[Any] = Field(default_factory=list)


SCHEMA_MODEL_MAP = {
    "meal_plan_research_result_v1": MealPlanResearchResult,
    "diet_history_audit_result_v1": DietHistoryAuditResult,
}

EXPECTED_RESULT_TYPES = {
    "meal_plan_research_result_v1": "meal_plan_research",
    "diet_history_audit_result_v1": "diet_history_audit",
}


def validate_subagent_schema(
    data: dict[str, Any],
    output_schema: str | None,
) -> tuple[dict[str, Any], list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    if not output_schema:
        return data, errors, warnings

    model = SCHEMA_MODEL_MAP.get(output_schema)
    if not model:
        warnings.append(f"Unknown output schema: {output_schema}")
        return data, errors, warnings

    try:
        validated = model.model_validate(data)
        normalized = validated.model_dump()
    except ValidationError as exc:
        errors.append(f"Schema validation failed for {output_schema}: {exc.errors()}")
        normalized = data

    expected_type = EXPECTED_RESULT_TYPES.get(output_schema)
    result_type = normalized.get("result_type")
    if expected_type and result_type != expected_type:
        warnings.append(
            f"result_type mismatch for {output_schema}: expected {expected_type}, got {result_type}"
        )

    return normalized, errors, warnings


__all__ = [
    "MealPlanResearchResult",
    "DietHistoryAuditResult",
    "validate_subagent_schema",
]
