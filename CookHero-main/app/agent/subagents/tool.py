"""Wrap subagents as read-only tools for the main agent."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Awaitable, Callable, Optional

from app.agent.subagents.result_parser import parse_subagent_result
from app.agent.tools.base import BaseTool
from app.agent.types import ToolResult, TraceStep
from app.diet.memory.diet_context_builder import diet_memory_context_builder

if TYPE_CHECKING:
    from app.agent.subagents.base import BaseSubagent

logger = logging.getLogger(__name__)


class SubagentTool(BaseTool):
    def __init__(self, subagent: "BaseSubagent"):
        self.subagent = subagent
        self.name = f"subagent_{subagent.name}"
        self.description = self._build_description(subagent)
        self.parameters = self._build_parameters()
        super().__init__()

    def _build_description(self, subagent: "BaseSubagent") -> str:
        use_when = subagent.config.use_when or [
            "Only use when a task needs long-context, read-only research, broad search, or period analysis."
        ]
        do_not_use_when = subagent.config.do_not_use_when or [
            "Do not use for food logging, plan saving, memory writing, forgetting memory, or simple Q&A."
        ]
        return (
            f"Read-only subagent: {subagent.config.display_name}\n"
            f"description: {subagent.description}\n"
            f"use_when: {'; '.join(use_when)}\n"
            f"do_not_use_when: {'; '.join(do_not_use_when)}\n"
            f"read_only: {subagent.config.read_only}\n"
            f"context_profile: {subagent.config.context_profile}\n"
            f"output_schema: {subagent.config.output_schema or 'plain_text'}\n"
            "Only call this when the task needs long-context, read-only research, broad search, or periodic analysis.\n"
            "Do not use for food logging, plan saving, memory writing, forgetting memory, or simple Q&A.\n"
            "不用于记录饮食，不用于保存计划，不用于写记忆，不用于忘记记忆，不用于简单问答。"
        )

    @staticmethod
    def _build_parameters() -> dict:
        return {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Concrete read-only research task for the subagent to complete.",
                },
                "background": {
                    "type": "string",
                    "description": "Optional extra background from the main agent.",
                },
            },
            "required": ["task"],
        }

    async def execute(
        self,
        task: str = "",
        background: Optional[str] = None,
        user_id: Optional[str] = None,
        event_handler: Optional[Callable[[TraceStep], Awaitable[None]]] = None,
        **kwargs,
    ) -> ToolResult:
        if not task:
            return ToolResult(success=False, error="Task description is required")

        actual_user_id = user_id or kwargs.get("user_id")
        if background is not None and not isinstance(background, str):
            try:
                background = json.dumps(background, ensure_ascii=False, default=str)
            except Exception:
                background = str(background)

        try:
            logger.info("Executing subagent %s with task: %s", self.subagent.name, task[:100])
            effective_background = await self._build_background(
                task=task,
                user_id=actual_user_id,
                background=background,
            )
            result = await self.subagent.execute(
                task=task,
                user_id=actual_user_id,
                background=effective_background,
                event_handler=event_handler,
            )
            return self._format_subagent_result(result)
        except Exception as exc:
            logger.exception("SubagentTool %s execution failed: %s", self.name, exc)
            return ToolResult(success=False, error=f"Subagent execution failed: {str(exc)}")

    async def _build_background(
        self,
        *,
        task: str,
        user_id: str | None,
        background: str | None,
    ) -> str:
        parts: list[str] = []
        if background:
            parts.append(background)

        if user_id:
            memory_snapshot = await diet_memory_context_builder.build(
                user_id=user_id,
                current_message=task,
                actor=self.subagent.name,
                context_profile=self.subagent.config.context_profile,
                recent_messages=[],
            )
            if memory_snapshot.diet_context_text:
                parts.append("## Memory Snapshot\n" + memory_snapshot.diet_context_text)

        parts.append(
            "## Subagent Policy\n"
            "You are read-only.\n"
            "forbidden_actions:\n"
            "- write_memory\n"
            "- forget_memory\n"
            "- save_plan\n"
            "- modify_log\n"
            "- delete_log\n"
            "- call_subagent\n"
            f"expected_output_schema: {self.subagent.config.output_schema or 'plain_text'}\n"
            f"allow_memory_candidates: {self.subagent.config.allow_memory_candidates}"
        )
        return "\n\n".join(part for part in parts if part)

    def _format_subagent_result(self, result: ToolResult) -> ToolResult:
        if not result.success:
            return result
        raw_output = ""
        if isinstance(result.data, dict):
            value = result.data.get("result")
            if isinstance(value, str):
                raw_output = value
            else:
                raw_output = json.dumps(result.data, ensure_ascii=False, default=str)
        elif isinstance(result.data, str):
            raw_output = result.data
        else:
            raw_output = json.dumps(result.data, ensure_ascii=False, default=str)

        parsed_result = parse_subagent_result(
            text=raw_output,
            output_schema=self.subagent.config.output_schema,
            max_output_chars=self.subagent.config.max_output_chars,
            allow_memory_candidates=self.subagent.config.allow_memory_candidates,
        )
        return ToolResult(
            success=True,
            data={
                "subagent": self.subagent.name,
                "read_only": self.subagent.config.read_only,
                "context_profile": self.subagent.config.context_profile,
                "output_schema": self.subagent.config.output_schema,
                "result": parsed_result,
            },
        )


def create_subagent_tool(subagent: "BaseSubagent") -> SubagentTool:
    return SubagentTool(subagent)


__all__ = ["SubagentTool", "create_subagent_tool"]
