"""Selection logic for activating skills for the main agent."""

from __future__ import annotations

from app.agent.skills.base import SkillConfig
from app.agent.skills.registry import SkillRegistry, skill_registry


class SkillSelector:
    def __init__(self, registry: SkillRegistry | None = None) -> None:
        self.registry = registry or skill_registry

    def select(
        self,
        *,
        current_message: str,
        intent: str | None,
        tool_names: list[str] | None = None,
        operation: str | None = None,
    ) -> list[SkillConfig]:
        normalized_message = (current_message or "").lower()
        normalized_intent = (intent or "").lower()
        normalized_operation = (operation or "").lower()
        normalized_tools = {tool.lower() for tool in (tool_names or [])}

        selected: dict[str, SkillConfig] = {}

        def add(name: str) -> None:
            skill = self.registry.get(name)
            if skill and skill.enabled:
                selected[skill.name] = skill

        if normalized_intent in {
            "today_log_query",
            "food_log",
            "food_log_edit",
            "diet_record",
            "diet_modify",
        } or any(
            keyword in normalized_message
            for keyword in ("记录饮食", "修改饮食", "补充饮食", "早餐", "午餐", "晚餐", "吃了")
        ):
            add("food_log_parse_rules")

        if (
            normalized_intent in {"memory_management", "memory_write", "memory_update", "memory_forget"}
            or normalized_operation in {"memory_management", "memory_write", "memory_update", "memory_forget"}
            or {"memory_write", "memory_forget"} & normalized_tools
            or any(
                keyword in normalized_message
                for keyword in ("记住", "以后", "从现在开始", "忘记", "不要再记")
            )
        ):
            add("memory_write_policy")

        if (
            normalized_intent in {
                "meal_recommendation",
                "weekly_analysis",
                "nutrition_analysis",
                "diet_plan",
                "plan_query",
            }
            or normalized_operation in {
                "meal_recommendation",
                "weekly_analysis",
                "nutrition_analysis",
                "diet_plan",
                "plan_query",
            }
            or "weekly_analysis" in normalized_message
            or "meal_recommendation" in normalized_message
            or any(keyword in normalized_message for keyword in ("营养", "推荐", "饮食计划"))
        ):
            add("nutrition_safety_checklist")

        if (
            normalized_intent in {"diet_plan", "plan_query", "meal_plan", "meal_recommendation"}
            or normalized_operation in {"diet_plan", "plan_query", "meal_plan", "meal_recommendation"}
            or "diet_plan" in normalized_tools
            or "meal plan" in normalized_message
            or any(keyword in normalized_message for keyword in ("饮食计划", "多天", "meal plan"))
        ):
            add("diet_plan_output_template")

        return sorted(selected.values(), key=lambda item: item.priority)


skill_selector = SkillSelector()
