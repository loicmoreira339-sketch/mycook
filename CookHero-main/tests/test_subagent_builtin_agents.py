from __future__ import annotations

from app.agent.subagents import register_builtin_subagents, subagent_registry


def test_builtin_subagents_registered():
    subagent_registry.clear()
    register_builtin_subagents()

    names = set(subagent_registry.get_builtin_names())
    assert "meal_plan_researcher" in names
    assert "diet_history_auditor" in names


def test_builtin_subagents_are_read_only_without_forbidden_tools():
    subagent_registry.clear()
    register_builtin_subagents()

    forbidden = {"diet_log", "diet_plan", "memory_write", "memory_forget"}
    for name in ("meal_plan_researcher", "diet_history_auditor"):
        subagent = subagent_registry.get_builtin_subagent(name)
        assert subagent is not None
        assert subagent.config.read_only is True
        assert not (set(subagent.config.tools) & forbidden)
