from __future__ import annotations

from app.agent.context import STATIC_MEMORY_RULES
from app.agent.subagents import register_builtin_subagents, subagent_registry
from app.agent.subagents.tool import SubagentTool


def test_agent_rules_include_misroute_examples():
    assert "我今天吃了两个鸡蛋" in STATIC_MEMORY_RULES
    assert "帮我制定一周减脂餐" in STATIC_MEMORY_RULES
    assert "100g 鸡胸肉多少蛋白质" in STATIC_MEMORY_RULES


def test_builtin_subagent_tool_descriptions_include_do_not_use_examples():
    subagent_registry.clear()
    register_builtin_subagents()

    meal_tool = SubagentTool(subagent_registry.get_builtin_subagent("meal_plan_researcher"))
    audit_tool = SubagentTool(subagent_registry.get_builtin_subagent("diet_history_auditor"))

    assert "不用于记录饮食" in meal_tool.description
    assert "不用于保存计划" in meal_tool.description
    assert "不用于查询今天吃了什么" in audit_tool.description
    assert "不用于单个食物营养问答" in audit_tool.description
