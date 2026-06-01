from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.agent.context import AgentContextBuilder
from app.agent.skills.registry import skill_registry
from app.agent.skills.selector import SkillSelector
from app.agent.types import AgentConfig, AgentContext


def test_skill_registry_loads_builtin_skills():
    skills = {skill.name for skill in skill_registry.list_enabled()}
    assert {
        "food_log_parse_rules",
        "memory_write_policy",
        "nutrition_safety_checklist",
        "diet_plan_output_template",
    }.issubset(skills)


def test_skill_selector_picks_food_log_parse_rules():
    selector = SkillSelector()
    skills = selector.select(current_message="breakfast log", intent="today_log_query")
    assert [skill.name for skill in skills] == ["food_log_parse_rules"]


def test_skill_selector_picks_memory_write_policy():
    selector = SkillSelector()
    skills = selector.select(
        current_message="\u8bb0\u4f4f\u6211\u4e0d\u5403\u9999\u83dc",
        intent=None,
    )
    assert "memory_write_policy" in [skill.name for skill in skills]


def test_skill_selector_picks_plan_related_skills():
    selector = SkillSelector()
    skills = selector.select(
        current_message="meal plan for three days",
        intent="meal_recommendation",
    )
    names = [skill.name for skill in skills]
    assert "nutrition_safety_checklist" in names
    assert "diet_plan_output_template" in names


@pytest.mark.asyncio
async def test_agent_context_builder_includes_active_skills(monkeypatch):
    class Repo:
        async def get_compressed_summary(self, session_id):
            return None, 0

        async def get_recent_messages(self, session_id, skip, limit):
            return []

    async def fake_get_user_by_id(user_id):
        return SimpleNamespace(profile="profile text", user_instruction="instruction text")

    async def fake_sync_user_subagents(user_id):
        return []

    async def fake_diet_context_build(**kwargs):
        return SimpleNamespace(
            intent="meal_recommendation",
            model_dump=lambda: {
                "intent": "meal_recommendation",
                "profile_summary": "profile summary",
            },
            diet_context_text="packed diet context",
            memory_events=[],
            semantic_memories=[],
            context_sources=[{"type": "diet_profile"}],
            truncated_sections=[],
            token_estimate=120,
        )

    monkeypatch.setattr("app.agent.context.user_service.get_user_by_id", fake_get_user_by_id)
    monkeypatch.setattr(
        "app.agent.context.diet_memory_context_builder.build",
        fake_diet_context_build,
    )
    monkeypatch.setattr(
        "app.services.subagent_service.subagent_service.sync_user_subagents",
        fake_sync_user_subagents,
    )
    monkeypatch.setattr(
        "app.agent.context.AgentHub.get_agent_config",
        lambda name: AgentConfig(
            name=name,
            description="test agent",
            system_prompt="system prompt",
        ),
    )
    monkeypatch.setattr(
        "app.agent.context.AgentHub.get_tool_schemas",
        lambda selected_tools, user_id=None: [{"function": {"name": "diet_plan"}}],
    )

    builder = AgentContextBuilder(repository=Repo())
    session = SimpleNamespace(id="sess-1", user_id="user-1")
    context = await builder.build(
        session=session,
        current_message="meal plan for three days",
        user_id="user-1",
        agent_name="default",
    )

    assert context.active_skills
    assert context.active_skill_text
    assert "nutrition_safety_checklist" in context.active_skill_text
    assert "diet_plan_output_template" in context.active_skill_text


def test_build_messages_contains_active_skills_system_message():
    builder = AgentContextBuilder()
    context = AgentContext(
        system_prompt="system prompt",
        user_id="user-1",
        current_message="meal plan for three days",
        active_skills=[{"name": "nutrition_safety_checklist"}],
        active_skill_text="### nutrition_safety_checklist\ncheck allergies first",
    )

    messages = builder.build_messages(context)

    active_skill_messages = [
        message
        for message in messages
        if message["role"] == "system" and "## Active Skills" in str(message["content"])
    ]
    assert active_skill_messages
