"""Public entrypoint for the Agent module."""

from app.agent.agents import BaseAgent, DefaultAgent
from app.agent.context import (
    AgentContextBuilder,
    AgentContextCompressor,
    agent_context_builder,
    agent_context_compressor,
)
from app.agent.prompts import DEFAULT_AGENT_SYSTEM_PROMPT
from app.agent.registry import AgentHub
from app.agent.service import AgentService, agent_service
from app.agent.tools.base import BaseTool, MCPTool, ToolExecutor
from app.agent.tools.providers import (
    LocalToolProvider,
    MCPToolProvider,
    SubagentToolProvider,
)
from app.agent.types import (
    AgentChunk,
    AgentChunkType,
    AgentConfig,
    AgentContext,
    AgentMessage,
    AgentSession,
    ToolCallInfo,
    ToolResult,
    ToolResultInfo,
    TraceStep,
)


def setup_agent_module() -> None:
    """Register builtin providers, tools, subagents, and agent configs."""
    if not AgentHub.list_providers():
        AgentHub.register_provider(LocalToolProvider())
        AgentHub.register_provider(MCPToolProvider())
        AgentHub.register_provider(SubagentToolProvider())

    from app.agent.tools.common import register_common_tools
    from app.agent.subagents import register_builtin_subagents
    from app.diet.tools import register_diet_tools

    register_common_tools()
    register_diet_tools()
    register_builtin_subagents()
    _register_builtin_agents()


async def setup_mcp_servers() -> None:
    from app.agent.tools.mcp.setup import register_mcp_servers

    await register_mcp_servers()


def _register_builtin_agents() -> None:
    default_config = AgentConfig(
        name="default",
        description="通用助手 Agent，可进行对话并在需要时调用工具完成任务。",
        system_prompt=DEFAULT_AGENT_SYSTEM_PROMPT,
        tools=[],
        max_iterations=10,
    )
    AgentHub.register_agent(DefaultAgent, default_config)

    diet_assistant_config = AgentConfig(
        name="diet_assistant",
        description="饮食记忆增强型助手，优先参考今日饮食、本周计划、长期忌口和近期趋势。",
        system_prompt=DEFAULT_AGENT_SYSTEM_PROMPT
        + "\n\n你是 CookHero 的专属饮食助手。"
        + "\n- 涉及“我今天吃了什么 / 我最近 / 我这周 / 适合我”的问题，优先参考 Diet Memory Context。"
        + "\n- 如果上下文缺少事实，必须调用 diet_log、diet_analysis、diet_context_search 等工具补足。"
        + "\n- 涉及忌口、过敏、长期目标时，必须检查长期记忆。"
        + "\n- 用户要求记住/忘记偏好时，必须调用 memory_write / memory_forget。"
        + "\n- 不允许凭空假设用户吃了什么；推荐时应简洁说明参考依据。",
        tools=[
            "diet_log",
            "diet_plan",
            "diet_analysis",
            "knowledge_base_search",
            "memory_search",
            "memory_write",
            "memory_forget",
            "diet_context_search",
            "diet_history_context_search",
        ],
        max_iterations=12,
    )
    AgentHub.register_agent(DefaultAgent, diet_assistant_config)


__all__ = [
    "AgentChunk",
    "AgentChunkType",
    "AgentConfig",
    "AgentContext",
    "AgentMessage",
    "AgentSession",
    "ToolCallInfo",
    "ToolResult",
    "ToolResultInfo",
    "TraceStep",
    "BaseAgent",
    "DefaultAgent",
    "BaseTool",
    "MCPTool",
    "ToolExecutor",
    "AgentService",
    "agent_service",
    "AgentContextBuilder",
    "AgentContextCompressor",
    "agent_context_builder",
    "agent_context_compressor",
    "setup_agent_module",
    "setup_mcp_servers",
]
