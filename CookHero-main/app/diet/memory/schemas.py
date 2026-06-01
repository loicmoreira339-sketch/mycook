"""Schemas for the Diet Memory System."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Optional

from pydantic import BaseModel, Field

from app.diet.memory.context_profiles import (
    DIET_HISTORY_AUDIT_CONTEXT,
    MAIN_AGENT_CONTEXT,
    MEAL_PLAN_RESEARCH_CONTEXT,
    ContextActor,
    ContextProfile,
)


class MemoryCandidate(BaseModel):
    user_id: str
    memory_type: str
    content: str
    normalized_key: Optional[str] = None
    value_json: Optional[dict[str, Any]] = None
    evidence: Optional[dict[str, Any]] = None
    source: str
    confidence: float = 1.0
    importance: int = 5
    expires_at: Optional[datetime] = None
    valid_from: Optional[datetime] = None


class MemoryQuery(BaseModel):
    user_id: str
    message: str
    session_id: Optional[str] = None
    limit: int = 10
    memory_types: list[str] = Field(default_factory=list)
    include_semantic: bool = True
    include_events: bool = True


class RetrievedMemory(BaseModel):
    memory_id: str
    content: str
    memory_type: str
    source: str
    importance: int = 5
    confidence: float = 1.0
    relevance_score: float = 0.0
    recency_score: float = 0.0
    usage_score: float = 0.0
    final_score: float = 0.0
    normalized_key: Optional[str] = None
    expires_at: Optional[datetime] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DietMemoryContext(BaseModel):
    intent: str
    user_id: str
    session_id: Optional[str] = None
    message: str
    actor: Optional[str] = None
    context_profile: Optional[str] = None
    date_range: Optional[dict[str, Any]] = None
    today_summary: Optional[dict[str, Any]] = None
    today_logs: list[dict[str, Any]] = Field(default_factory=list)
    week_plan: list[dict[str, Any]] = Field(default_factory=list)
    profile: Optional[dict[str, Any]] = None
    profile_summary: Optional[str] = None
    trends: list[dict[str, Any]] = Field(default_factory=list)
    weekly_report: Optional[dict[str, Any]] = None
    daily_summaries: list[dict[str, Any]] = Field(default_factory=list)
    missing_days: list[str] = Field(default_factory=list)
    memory_events: list[dict[str, Any]] = Field(default_factory=list)
    semantic_memories: list[dict[str, Any]] = Field(default_factory=list)
    context_sources: list[dict[str, Any]] = Field(default_factory=list)
    diet_context_text: Optional[str] = None
    truncated_sections: list[str] = Field(default_factory=list)
    token_estimate: int | None = 0


class ContextSection(BaseModel):
    name: str
    text: str
    priority: int = 5
    source_type: str = "system"
    metadata: dict[str, Any] = Field(default_factory=dict)


class PackedContext(BaseModel):
    final_messages: list[dict[str, Any]]
    packed_context_text: str
    context_sources: list[dict[str, Any]]
    truncated_sections: list[str]
    token_estimate: int


class DailyContextCachePayload(BaseModel):
    user_id: str
    date: date
    total_calories: float = 0.0
    total_protein: float = 0.0
    total_fat: float = 0.0
    total_carbs: float = 0.0
    meals: dict[str, list[str]] = Field(default_factory=dict)
    summary_text: Optional[str] = None


class STMSummaryPayload(BaseModel):
    round: int = 0
    summary: str
    memories_used: list[str] = Field(default_factory=list)
    updated_at: datetime


class NaturalLanguageForgetRequest(BaseModel):
    user_id: str
    query: str


class MemoryContextPreview(BaseModel):
    intent: str
    context_sources: list[dict[str, Any]]
    diet_context_text: Optional[str] = None
    memory_events: list[dict[str, Any]] = Field(default_factory=list)
    semantic_memories: list[dict[str, Any]] = Field(default_factory=list)
    truncated_sections: list[str] = Field(default_factory=list)


__all__ = [
    "ContextActor",
    "ContextProfile",
    "MAIN_AGENT_CONTEXT",
    "MEAL_PLAN_RESEARCH_CONTEXT",
    "DIET_HISTORY_AUDIT_CONTEXT",
    "MemoryCandidate",
    "MemoryQuery",
    "RetrievedMemory",
    "DietMemoryContext",
    "ContextSection",
    "PackedContext",
    "DailyContextCachePayload",
    "STMSummaryPayload",
    "NaturalLanguageForgetRequest",
    "MemoryContextPreview",
]
