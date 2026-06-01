"""Builtin read-only subagent for meal plan research."""

from __future__ import annotations

import logging
from typing import Awaitable, Callable, Optional

from app.agent.registry import AgentHub
from app.agent.subagents.base import BaseSubagent, SubagentConfig
from app.agent.types import ToolResult, TraceStep

logger = logging.getLogger(__name__)

MEAL_PLAN_RESEARCHER_SYSTEM_PROMPT = """You are CookHero's read-only meal plan researcher.
- You are read-only and produce draft plans only.
- Do not save plans.
- Do not write long-term memory.
- Do not call mutating tools.
- Do not modify user diet logs.
- Output must be JSON.
- You may return memory_candidates, but they are only candidates for the main agent.
- Do not expose hidden chain-of-thought.
- Do not paste long search excerpts.
"""


def _filter_available_tools(candidate_tools: list[str]) -> list[str]:
    filtered: list[str] = []
    for tool_name in candidate_tools:
        if AgentHub.get_tool(tool_name):
            filtered.append(tool_name)
        else:
            logger.warning("Skipping unavailable builtin subagent tool: %s", tool_name)
    return filtered


class MealPlanResearcherSubagent(BaseSubagent):
    @classmethod
    def get_default_config(cls) -> SubagentConfig:
        return SubagentConfig(
            name="meal_plan_researcher",
            display_name="饮食计划研究器",
            description="只读研究多天饮食计划草案、候选搭配和约束检查。",
            system_prompt=MEAL_PLAN_RESEARCHER_SYSTEM_PROMPT,
            tools=_filter_available_tools(
                [
                    "datetime",
                    "web_search",
                    "knowledge_base_search",
                    "diet_context_search",
                    "memory_search",
                    "diet_analysis",
                ]
            ),
            max_iterations=12,
            enabled=True,
            builtin=True,
            category="diet",
            use_when=[
                "用户要求 3 天以上饮食计划。",
                "用户要求结合忌口、过敏、目标、预算、烹饪时间。",
                "需要搜索食谱、候选方案、营养搭配。",
                "中间候选方案很多，主 Agent 不需要看到完整过程。",
                "需要生成计划草案，但尚未保存。",
            ],
            do_not_use_when=[
                "不用于记录饮食。",
                "不用于保存计划。",
                "不用于修改计划中的单个餐次。",
                "不用于简单营养问答。",
                "一次普通工具调用即可完成。",
            ],
            context_profile="meal_plan_research_context",
            read_only=True,
            output_schema="meal_plan_research_result_v1",
            max_output_chars=6000,
            allow_memory_candidates=True,
        )

    async def execute(
        self,
        task: str,
        user_id: Optional[str] = None,
        background: Optional[str] = None,
        event_handler: Optional[Callable[[TraceStep], Awaitable[None]]] = None,
    ) -> ToolResult:
        return await self.run_with_tools(
            task=task,
            user_id=user_id,
            background=background,
            event_handler=event_handler,
        )


__all__ = ["MealPlanResearcherSubagent"]
