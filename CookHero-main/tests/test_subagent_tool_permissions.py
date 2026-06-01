from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.agent.subagents.base import BaseSubagent, SubagentConfig
from app.agent.subagents.tool import SubagentTool
from app.agent.types import ToolResult
from app.services.subagent_service import SubagentService


class DummySubagent(BaseSubagent):
    async def execute(self, task: str, user_id=None, background=None, event_handler=None):
        self.last_task = task
        self.last_user_id = user_id
        self.last_background = background
        return ToolResult(success=True, data={"result": "x" * 8000})


@pytest.mark.parametrize(
    "tool_name",
    ["diet_log", "diet_plan", "memory_write", "memory_forget", "subagent_other"],
)
def test_subagent_service_rejects_forbidden_tools(tool_name):
    service = SubagentService()
    with pytest.raises(ValueError):
        service._validate_tools([tool_name], user_id="user-a", read_only=True)


def test_subagent_tool_description_contains_policy_fields():
    config = SubagentConfig(
        name="researcher",
        display_name="Researcher",
        description="does research",
        system_prompt="prompt",
        use_when=["long research"],
        do_not_use_when=["simple qa"],
        output_schema="schema_v1",
    )
    tool = SubagentTool(DummySubagent(config))
    assert "use_when:" in tool.description
    assert "do_not_use_when:" in tool.description
    assert "read_only:" in tool.description
    assert "output_schema:" in tool.description
    assert "Do not use for food logging" in tool.description


@pytest.mark.asyncio
async def test_subagent_tool_builds_actor_aware_memory_snapshot_and_truncates(monkeypatch):
    config = SubagentConfig(
        name="meal_plan_researcher",
        display_name="Meal Plan Researcher",
        description="does research",
        system_prompt="prompt",
        context_profile="meal_plan_research_context",
        output_schema="meal_plan_research_result_v1",
        max_output_chars=200,
        allow_memory_candidates=True,
    )
    subagent = DummySubagent(config)
    tool = SubagentTool(subagent)

    async def fake_build(**kwargs):
        assert kwargs["actor"] == "meal_plan_researcher"
        assert kwargs["context_profile"] == "meal_plan_research_context"
        return SimpleNamespace(diet_context_text="snapshot text")

    monkeypatch.setattr("app.agent.subagents.tool.diet_memory_context_builder.build", fake_build)

    result = await tool.execute(task="research this", user_id="user-a")

    assert result.success is True
    assert "## Memory Snapshot" in (subagent.last_background or "")
    assert "You are read-only." in (subagent.last_background or "")
    assert "expected_output_schema: meal_plan_research_result_v1" in (subagent.last_background or "")
    assert result.data["subagent"] == "meal_plan_researcher"
    assert result.data["read_only"] is True
    assert result.data["result"]["parsed"] is False
    assert result.data["result"]["output_truncated"] is True
    assert len(result.data["result"]["raw_text"]) <= 200
