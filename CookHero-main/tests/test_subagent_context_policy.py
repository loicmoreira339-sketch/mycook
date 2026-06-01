from __future__ import annotations

from app.agent.context import STATIC_MEMORY_RULES
from app.agent.subagents.base import SubagentConfig


def test_subagent_config_to_dict_and_from_dict_support_new_fields():
    config = SubagentConfig(
        name="researcher",
        display_name="Researcher",
        description="desc",
        system_prompt="prompt",
        tools=["datetime"],
        use_when=["long research"],
        do_not_use_when=["simple qa"],
        context_profile="meal_plan_research_context",
        read_only=True,
        output_schema="schema_v1",
        max_output_chars=4321,
        allow_memory_candidates=True,
    )

    payload = config.to_dict()
    restored = SubagentConfig.from_dict(payload)

    assert restored.use_when == ["long research"]
    assert restored.do_not_use_when == ["simple qa"]
    assert restored.context_profile == "meal_plan_research_context"
    assert restored.read_only is True
    assert restored.output_schema == "schema_v1"
    assert restored.max_output_chars == 4321
    assert restored.allow_memory_candidates is True


def test_subagent_config_old_dict_uses_defaults():
    restored = SubagentConfig.from_dict(
        {
            "name": "legacy",
            "display_name": "Legacy",
            "description": "legacy desc",
            "system_prompt": "legacy prompt",
            "tools": [],
        }
    )

    assert restored.use_when == []
    assert restored.do_not_use_when == []
    assert restored.context_profile == "main_agent_context"
    assert restored.read_only is True
    assert restored.output_schema is None
    assert restored.max_output_chars == 6000
    assert restored.allow_memory_candidates is False


def test_main_agent_rules_include_read_only_subagent_policy():
    assert "Subagents 只能做只读长任务" in STATIC_MEMORY_RULES
    assert "主 Agent 是唯一可以写长期记忆" in STATIC_MEMORY_RULES
    assert "memory_candidates" in STATIC_MEMORY_RULES
