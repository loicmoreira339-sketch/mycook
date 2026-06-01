"""Types used by the Agent module."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel


class AgentChunkType(str, Enum):
    CONTENT = "content"
    TRACE = "trace"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    VISION = "vision"
    ERROR = "error"
    DONE = "done"


@dataclass
class AgentChunk:
    type: AgentChunkType
    data: Any


@dataclass
class ToolCallInfo:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolResultInfo:
    tool_call_id: str
    name: str
    success: bool
    result: Any
    error: str | None = None


@dataclass
class TraceStep:
    iteration: int
    action: Literal["tool_call", "tool_result", "finish", "error", "subagent_output"]
    tool_calls: list[dict] | None = None
    content: str | None = None
    error: str | None = None
    source: Literal["agent", "subagent"] = "agent"
    subagent_name: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class ToolResult(BaseModel):
    success: bool
    data: Any = None
    error: str | None = None


@dataclass
class AgentContext:
    system_prompt: str
    user_id: str | None = None
    session_id: str | None = None
    user_profile: str | None = None
    user_instruction: str | None = None
    history_summary: str | None = None
    recent_messages: list[dict] = field(default_factory=list)
    available_tools: list[dict] = field(default_factory=list)
    current_message: str = ""
    images: list[dict] | None = None
    vision_analysis: dict | None = None
    vision_tool_call_id: str | None = None
    diet_context: dict | None = None
    diet_context_text: str | None = None
    memory_events: list[dict] = field(default_factory=list)
    semantic_memories: list[dict] = field(default_factory=list)
    context_sources: list[dict] = field(default_factory=list)
    active_skills: list[dict] = field(default_factory=list)
    active_skill_text: str | None = None
    prompt_cache_static_prefix: str | None = None
    dynamic_context_text: str | None = None
    truncated_sections: list[str] = field(default_factory=list)
    token_estimate: int | None = None


@dataclass
class AgentConfig:
    name: str
    description: str
    system_prompt: str
    tools: list[str] = field(default_factory=list)
    max_iterations: int = 32


@dataclass
class AgentSession:
    id: str
    user_id: str
    agent_name: str
    created_at: datetime
    updated_at: datetime
    compressed_summary: str | None = None
    compressed_count: int = 0


@dataclass
class AgentMessage:
    id: str
    session_id: str
    role: Literal["user", "assistant", "tool"]
    content: str
    created_at: datetime
    trace: list[dict] | None = None
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None
    tool_name: str | None = None
