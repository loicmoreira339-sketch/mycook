"""Builtin read-only subagent for diet history audits."""

from __future__ import annotations

import logging
from typing import Awaitable, Callable, Optional

from app.agent.registry import AgentHub
from app.agent.subagents.base import BaseSubagent, SubagentConfig
from app.agent.types import ToolResult, TraceStep

logger = logging.getLogger(__name__)

DIET_HISTORY_AUDITOR_SYSTEM_PROMPT = """You are CookHero's read-only diet history auditor.
- You are read-only and only perform period analysis.
- Do not write long-term memory.
- Do not modify diet logs.
- Do not save plans.
- Output must be JSON.
- memory_candidates are only candidates for the main agent to review.
- Prefer daily summaries, weekly reports, and trends.
- Do not return complete raw logs.
- Do not expose hidden chain-of-thought.
"""


def _filter_available_tools(candidate_tools: list[str]) -> list[str]:
    filtered: list[str] = []
    for tool_name in candidate_tools:
        if AgentHub.get_tool(tool_name):
            filtered.append(tool_name)
        else:
            logger.warning("Skipping unavailable builtin subagent tool: %s", tool_name)
    return filtered


class DietHistoryAuditorSubagent(BaseSubagent):
    @classmethod
    def get_default_config(cls) -> SubagentConfig:
        return SubagentConfig(
            name="diet_history_auditor",
            display_name="饮食历史审计器",
            description="只读分析较长周期饮食模式、趋势、计划偏差和候选长期问题。",
            system_prompt=DIET_HISTORY_AUDITOR_SYSTEM_PROMPT,
            tools=_filter_available_tools(
                [
                    "diet_history_context_search",
                    "diet_context_search",
                    "memory_search",
                    "diet_analysis",
                    "datetime",
                ]
            ),
            max_iterations=12,
            enabled=True,
            builtin=True,
            category="diet",
            use_when=[
                "用户问我最近饮食有什么问题。",
                "用户问过去一周或一个月吃得怎么样。",
                "用户要求计划 vs 实际执行偏差分析。",
                "用户要求长期模式总结、趋势分析、周期复盘。",
                "需要分析较长时间范围的 daily summaries 或 weekly reports。",
            ],
            do_not_use_when=[
                "不用于查询今天吃了什么。",
                "不用于记录、修改、删除饮食。",
                "不用于单个食物营养问答。",
                "不用于非常短的摘要。",
            ],
            context_profile="diet_history_audit_context",
            read_only=True,
            output_schema="diet_history_audit_result_v1",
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


__all__ = ["DietHistoryAuditorSubagent"]
