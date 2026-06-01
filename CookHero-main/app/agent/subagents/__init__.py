"""Subagent module exports and builtin registration."""

from app.agent.subagents.base import BaseSubagent, SubagentConfig
from app.agent.subagents.registry import SubagentRegistry, subagent_registry
from app.agent.subagents.tool import SubagentTool, create_subagent_tool


def register_builtin_subagents() -> None:
    from app.agent.subagents.builtin.diet_history_auditor import (
        DietHistoryAuditorSubagent,
    )
    from app.agent.subagents.builtin.meal_plan_researcher import (
        MealPlanResearcherSubagent,
    )

    subagent_registry.register_builtin(
        MealPlanResearcherSubagent,
        MealPlanResearcherSubagent.get_default_config(),
    )
    subagent_registry.register_builtin(
        DietHistoryAuditorSubagent,
        DietHistoryAuditorSubagent.get_default_config(),
    )


__all__ = [
    "BaseSubagent",
    "SubagentConfig",
    "SubagentRegistry",
    "subagent_registry",
    "SubagentTool",
    "create_subagent_tool",
    "register_builtin_subagents",
]
