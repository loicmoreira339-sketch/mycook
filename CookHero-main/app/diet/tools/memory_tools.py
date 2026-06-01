"""Memory tools for the diet agent."""

from __future__ import annotations

from datetime import date
from typing import Optional

from app.agent.tools.base import BaseTool
from app.agent.types import ToolResult
from app.diet.memory.diet_context_builder import diet_memory_context_builder
from app.diet.memory.memory_forget_service import memory_forget_service
from app.diet.memory.memory_repository import memory_repository
from app.diet.memory.memory_writer import memory_writer


class MemorySearchTool(BaseTool):
    name = "memory_search"
    description = "查询当前用户的长期饮食记忆、偏好、限制、目标和系统总结。"
    parameters = {
        "type": "object",
        "properties": {
            "user_id": {"type": "string"},
            "query": {"type": "string"},
            "memory_type": {"type": "string"},
            "status": {"type": "string"},
            "limit": {"type": "integer", "default": 10},
        },
        "required": ["user_id"],
    }

    async def execute(
        self,
        *,
        user_id: str,
        query: Optional[str] = None,
        memory_type: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 10,
        **kwargs,
    ) -> ToolResult:
        events = await memory_repository.list_events(
            user_id=user_id,
            memory_type=memory_type,
            status=status,
            limit=limit,
            offset=0,
        )
        if query:
            query_lower = query.lower()
            events = [
                event
                for event in events
                if query_lower in (event.content or "").lower()
                or query_lower in (event.normalized_key or "").lower()
            ]
        return ToolResult(success=True, data={"events": [event.to_dict() for event in events]})


class MemoryWriteTool(BaseTool):
    name = "memory_write"
    description = "当用户明确要求记住饮食偏好、忌口、目标时写入长期记忆。"
    parameters = {
        "type": "object",
        "properties": {
            "user_id": {"type": "string"},
            "message": {"type": "string"},
            "source_id": {"type": "string"},
        },
        "required": ["user_id", "message"],
    }

    async def execute(
        self, *, user_id: str, message: str, source_id: Optional[str] = None, **kwargs
    ) -> ToolResult:
        results = await memory_writer.process_conversation_message(
            user_id=user_id,
            message=message,
            conversation_id=source_id,
        )
        return ToolResult(success=True, data={"results": results})


class MemoryForgetTool(BaseTool):
    name = "memory_forget"
    description = "当用户要求忘记某个饮食记忆时删除或归档该记忆。"
    parameters = {
        "type": "object",
        "properties": {
            "user_id": {"type": "string"},
            "query": {"type": "string"},
            "memory_id": {"type": "string"},
        },
        "required": ["user_id"],
    }

    async def execute(
        self,
        *,
        user_id: str,
        query: Optional[str] = None,
        memory_id: Optional[str] = None,
        **kwargs,
    ) -> ToolResult:
        if memory_id:
            deleted = await memory_forget_service.delete_memory(user_id=user_id, memory_id=memory_id)
            return ToolResult(success=deleted, data={"deleted": deleted}, error=None if deleted else "memory not found")
        if query:
            result = await memory_forget_service.forget_by_query(user_id=user_id, query=query)
            return ToolResult(success=bool(result.get("deleted")), data=result, error=None if result.get("deleted") else result.get("reason"))
        return ToolResult(success=False, error="query or memory_id is required")


class DietContextSearchTool(BaseTool):
    name = "diet_context_search"
    description = "查询今日饮食、本周计划、长期画像、趋势和记忆上下文。"
    parameters = {
        "type": "object",
        "properties": {
            "user_id": {"type": "string"},
            "message": {"type": "string"},
            "session_id": {"type": "string"},
        },
        "required": ["user_id", "message"],
    }

    async def execute(
        self,
        *,
        user_id: str,
        message: str,
        session_id: Optional[str] = None,
        **kwargs,
    ) -> ToolResult:
        context = await diet_memory_context_builder.build(
            user_id=user_id,
            current_message=message,
            session_id=session_id,
            recent_messages=[],
            actor="main_agent",
            context_profile="main_agent_context",
        )
        return ToolResult(success=True, data=context.model_dump())


class DietHistoryContextSearchTool(BaseTool):
    name = "diet_history_context_search"
    description = "Build an actor-aware audit context for diet history review within a date range."
    parameters = {
        "type": "object",
        "properties": {
            "user_id": {"type": "string"},
            "start_date": {"type": "string", "description": "YYYY-MM-DD"},
            "end_date": {"type": "string", "description": "YYYY-MM-DD"},
            "include_daily_summaries": {"type": "boolean", "default": True},
            "include_weekly_reports": {"type": "boolean", "default": True},
            "include_trends": {"type": "boolean", "default": True},
            "include_raw_logs": {"type": "boolean", "default": False},
        },
        "required": ["user_id", "start_date", "end_date"],
    }

    async def execute(
        self,
        *,
        user_id: str,
        start_date: str,
        end_date: str,
        include_daily_summaries: bool = True,
        include_weekly_reports: bool = True,
        include_trends: bool = True,
        include_raw_logs: bool = False,
        **kwargs,
    ) -> ToolResult:
        try:
            start_date_value = date.fromisoformat(start_date)
            end_date_value = date.fromisoformat(end_date)
        except ValueError:
            return ToolResult(success=False, error="start_date and end_date must be valid YYYY-MM-DD dates")

        if end_date_value < start_date_value:
            return ToolResult(success=False, error="end_date must be on or after start_date")

        context = await diet_memory_context_builder.build(
            user_id=user_id,
            current_message=f"Analyze diet history from {start_date} to {end_date}",
            actor="diet_history_auditor",
            context_profile="diet_history_audit_context",
            intent_override="weekly_analysis",
            date_range=(start_date_value, end_date_value),
            recent_messages=[],
        )
        payload = context.model_dump()

        if not include_daily_summaries:
            payload["daily_summaries"] = []
        if not include_weekly_reports:
            payload["weekly_report"] = None
        if not include_trends:
            payload["trends"] = []
        if include_raw_logs:
            payload["raw_logs_notice"] = "raw logs are intentionally omitted for context safety"
        payload["today_logs"] = []

        return ToolResult(success=True, data=payload)
