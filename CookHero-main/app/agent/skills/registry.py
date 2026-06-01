"""Registry for builtin and reusable agent skills."""

from __future__ import annotations

import logging
from pathlib import Path

from app.agent.skills.base import SkillConfig

logger = logging.getLogger(__name__)

BUILTIN_SKILL_SPECS: tuple[dict[str, object], ...] = (
    {
        "name": "food_log_parse_rules",
        "description": "Rules for parsing and editing food logs safely.",
        "trigger_intents": [
            "today_log_query",
            "food_log",
            "food_log_edit",
            "diet_record",
            "diet_modify",
        ],
        "trigger_keywords": ["记录饮食", "修改饮食", "补充", "吃了", "早餐", "午餐", "晚餐"],
        "priority": 10,
        "filename": "food_log_parse_rules.md",
    },
    {
        "name": "memory_write_policy",
        "description": "Rules for writing, updating, and forgetting long-term memory.",
        "trigger_intents": ["memory_management", "memory_write", "memory_update", "memory_forget"],
        "trigger_keywords": ["记住", "以后", "从现在开始", "忘记", "不要再记"],
        "priority": 20,
        "filename": "memory_write_policy.md",
    },
    {
        "name": "nutrition_safety_checklist",
        "description": "Safety checklist for nutrition analysis and diet recommendations.",
        "trigger_intents": [
            "meal_recommendation",
            "weekly_analysis",
            "nutrition_analysis",
            "diet_plan",
            "plan_query",
        ],
        "trigger_keywords": ["营养", "推荐", "饮食计划", "meal plan", "weekly analysis"],
        "priority": 30,
        "filename": "nutrition_safety_checklist.md",
    },
    {
        "name": "diet_plan_output_template",
        "description": "Output template for multi-day meal plans and plan display.",
        "trigger_intents": ["diet_plan", "plan_query", "meal_plan", "meal_recommendation"],
        "trigger_keywords": ["饮食计划", "多天", "meal plan", "计划"],
        "priority": 40,
        "filename": "diet_plan_output_template.md",
    },
)


class SkillRegistry:
    def __init__(self, builtin_dir: Path | None = None) -> None:
        self._skills: dict[str, SkillConfig] = {}
        self._builtin_dir = builtin_dir or Path(__file__).resolve().parent / "builtin"
        self.register_builtin_skills()

    def register(self, skill: SkillConfig) -> None:
        self._skills[skill.name] = skill

    def get(self, name: str) -> SkillConfig | None:
        return self._skills.get(name)

    def list_enabled(self) -> list[SkillConfig]:
        return [skill for skill in self._skills.values() if skill.enabled]

    def register_builtin_skills(self) -> None:
        for spec in BUILTIN_SKILL_SPECS:
            filename = str(spec["filename"])
            content = self._read_builtin_content(filename)
            self.register(
                SkillConfig(
                    name=str(spec["name"]),
                    description=str(spec["description"]),
                    trigger_intents=list(spec.get("trigger_intents", [])),
                    trigger_keywords=list(spec.get("trigger_keywords", [])),
                    content=content,
                    priority=int(spec["priority"]),
                    enabled=True,
                )
            )

    def _read_builtin_content(self, filename: str) -> str:
        path = self._builtin_dir / filename
        try:
            return path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            logger.warning("Builtin skill markdown not found: %s", path)
        except OSError as exc:
            logger.warning("Failed to read builtin skill markdown %s: %s", path, exc)
        return ""


skill_registry = SkillRegistry()
