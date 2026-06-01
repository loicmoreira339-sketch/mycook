from __future__ import annotations

from datetime import date

import pytest

from app.diet.memory.diet_context_builder import DietMemoryContextBuilder


@pytest.mark.asyncio
async def test_default_actor_uses_main_agent_context(monkeypatch):
    builder = DietMemoryContextBuilder()
    import app.diet.memory.diet_context_builder as builder_module

    async def fake_summary(user_id, target_date):
        return {"summary_date": target_date.isoformat(), "total_calories": 1000}

    async def fake_logs(user_id, target_date):
        return [{"meal_type": "breakfast", "items": [{"food_name": "eggs"}]}]

    async def fake_week_plan(*args, **kwargs):
        return []

    async def fake_profile(*args, **kwargs):
        return {"profile_summary": "lean protein focus", "profile_version": 1}

    async def fake_trends(*args, **kwargs):
        return []

    async def fake_weekly_report(*args, **kwargs):
        return None

    async def fake_events(**kwargs):
        return [{"content": "avoid cilantro", "memory_type": "restriction", "importance": 9}]

    async def fake_semantic(**kwargs):
        return [{"content": "prefers high protein"}]

    retriever = builder_module.memory_retriever
    monkeypatch.setattr(retriever, "get_today_summary", fake_summary)
    monkeypatch.setattr(retriever, "get_today_logs", fake_logs)
    monkeypatch.setattr(retriever, "retrieve_week_plan", fake_week_plan)
    monkeypatch.setattr(retriever, "retrieve_profile", fake_profile)
    monkeypatch.setattr(retriever, "retrieve_trends", fake_trends)
    monkeypatch.setattr(retriever, "retrieve_trends_with_limit", fake_trends)
    monkeypatch.setattr(retriever, "retrieve_weekly_report", fake_weekly_report)
    monkeypatch.setattr(retriever, "retrieve_weekly_reports_in_range", fake_week_plan)
    monkeypatch.setattr(retriever, "retrieve_daily_summaries", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=([], [])))
    monkeypatch.setattr(retriever, "retrieve_memory_events", fake_events)
    monkeypatch.setattr(retriever, "retrieve_semantic_memories", fake_semantic)

    class Packed:
        packed_context_text = "packed-main"
        context_sources = [{"type": "packed"}]
        truncated_sections = []
        token_estimate = 77

    monkeypatch.setattr(builder_module.context_packer, "pack", lambda **kwargs: Packed())

    context = await builder.build(
        user_id="user-a",
        current_message="what did I eat today",
        recent_messages=[{"role": "assistant", "content": "recent"}],
    )

    assert context.actor == "main_agent"
    assert context.context_profile == "main_agent_context"
    assert context.diet_context_text == "packed-main"


@pytest.mark.asyncio
async def test_meal_plan_research_context_omits_recent_messages_and_raw_logs(monkeypatch):
    builder = DietMemoryContextBuilder()
    import app.diet.memory.diet_context_builder as builder_module

    retriever = builder_module.memory_retriever
    monkeypatch.setattr(retriever, "retrieve_profile", lambda *args, **kwargs: __import__("asyncio").sleep(0, result={"profile_summary": "profile", "profile_version": 1}))
    monkeypatch.setattr(retriever, "get_today_summary", lambda *args, **kwargs: __import__("asyncio").sleep(0, result={"summary_date": date.today().isoformat(), "total_calories": 1234}))
    monkeypatch.setattr(retriever, "get_today_logs", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=[{"meal_type": "lunch"}]))
    monkeypatch.setattr(retriever, "retrieve_week_plan", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=[{"plan_date": date.today().isoformat(), "meal_type": "dinner", "dishes": [{"name": "salmon"}]}]))
    monkeypatch.setattr(retriever, "retrieve_trends_with_limit", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=[{"period_type": "7d", "trend_summary": "protein stable"}]))
    monkeypatch.setattr(retriever, "retrieve_weekly_report", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=None))
    monkeypatch.setattr(retriever, "retrieve_weekly_reports_in_range", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=[]))
    monkeypatch.setattr(retriever, "retrieve_daily_summaries", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=([], [])))
    monkeypatch.setattr(retriever, "retrieve_memory_events", lambda **kwargs: __import__("asyncio").sleep(0, result=[
        {"content": "avoid peanuts", "memory_type": "restriction", "importance": 9},
        {"content": "likes fish", "memory_type": "explicit_preference", "importance": 7},
    ]))
    monkeypatch.setattr(retriever, "retrieve_semantic_memories", lambda **kwargs: __import__("asyncio").sleep(0, result=[{"content": "high protein"}]))

    packed_calls = {}

    class Packed:
        packed_context_text = "packed-research"
        context_sources = [{"type": "packed"}]
        truncated_sections = []
        token_estimate = 55

    def fake_pack(**kwargs):
        packed_calls.update(kwargs)
        return Packed()

    monkeypatch.setattr(builder_module.context_packer, "pack", fake_pack)

    context = await builder.build(
        user_id="user-a",
        current_message="plan my meals",
        actor="meal_plan_researcher",
        recent_messages=[{"role": "assistant", "content": "do not include"}],
    )

    assert context.context_profile == "meal_plan_research_context"
    assert context.today_logs == []
    assert packed_calls["recent_messages"] == []
    assert context.diet_context_text == "packed-research"


@pytest.mark.asyncio
async def test_diet_history_audit_context_supports_date_range_and_daily_summaries(monkeypatch):
    builder = DietMemoryContextBuilder()
    import app.diet.memory.diet_context_builder as builder_module

    retriever = builder_module.memory_retriever
    monkeypatch.setattr(retriever, "retrieve_profile", lambda *args, **kwargs: __import__("asyncio").sleep(0, result={"profile_summary": "profile", "profile_version": 1}))
    monkeypatch.setattr(retriever, "get_today_summary", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=None))
    monkeypatch.setattr(retriever, "get_today_logs", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=[{"meal_type": "breakfast"}]))
    monkeypatch.setattr(retriever, "retrieve_week_plan", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=[{"plan_date": "2026-05-01", "meal_type": "lunch", "dishes": [{"name": "bowl"}]}]))
    monkeypatch.setattr(retriever, "retrieve_trends_with_limit", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=[{"period_type": "30d", "trend_summary": "carbs high"}]))
    monkeypatch.setattr(retriever, "retrieve_weekly_report", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=None))
    monkeypatch.setattr(retriever, "retrieve_weekly_reports_in_range", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=[{"week_start_date": "2026-05-05", "summary": "weekly summary"}]))
    monkeypatch.setattr(retriever, "retrieve_daily_summaries", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=([
        {"summary_date": "2026-05-01", "total_calories": 1000, "total_protein": 60, "total_fat": 30, "total_carbs": 90}
    ], ["2026-05-02"])))
    monkeypatch.setattr(retriever, "retrieve_memory_events", lambda **kwargs: __import__("asyncio").sleep(0, result=[{"content": "goal: reduce sugar", "memory_type": "health_goal", "importance": 8}]))
    monkeypatch.setattr(retriever, "retrieve_semantic_memories", lambda **kwargs: __import__("asyncio").sleep(0, result=[]))

    class Packed:
        packed_context_text = "packed-audit"
        context_sources = [{"type": "packed"}]
        truncated_sections = ["daily_summaries"]
        token_estimate = 101

    monkeypatch.setattr(builder_module.context_packer, "pack", lambda **kwargs: Packed())

    context = await builder.build(
        user_id="user-a",
        current_message="audit my diet",
        actor="diet_history_auditor",
        date_range=(date(2026, 5, 1), date(2026, 5, 2)),
        recent_messages=[{"role": "assistant", "content": "unused"}],
    )

    assert context.context_profile == "diet_history_audit_context"
    assert context.date_range == {"start_date": "2026-05-01", "end_date": "2026-05-02"}
    assert context.daily_summaries or context.missing_days
    assert context.today_logs == []
    assert context.diet_context_text == "packed-audit"
