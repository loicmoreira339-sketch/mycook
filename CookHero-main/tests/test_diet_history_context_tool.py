from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.diet.tools.memory_tools import DietHistoryContextSearchTool


@pytest.mark.asyncio
async def test_diet_history_context_search_returns_context_dump(monkeypatch):
    tool = DietHistoryContextSearchTool()

    async def fake_build(**kwargs):
        return SimpleNamespace(
            model_dump=lambda: {
                "actor": "diet_history_auditor",
                "context_profile": "diet_history_audit_context",
                "diet_context_text": "packed",
                "today_logs": [],
                "daily_summaries": [{"summary_date": "2026-05-01"}],
                "trends": [{"period_type": "30d"}],
                "weekly_report": {"summary": "weekly"},
            }
        )

    monkeypatch.setattr(
        "app.diet.tools.memory_tools.diet_memory_context_builder.build",
        fake_build,
    )

    result = await tool.execute(
        user_id="user-a",
        start_date="2026-05-01",
        end_date="2026-05-07",
    )

    assert result.success is True
    assert result.data["context_profile"] == "diet_history_audit_context"
    assert result.data["diet_context_text"] == "packed"


@pytest.mark.asyncio
async def test_diet_history_context_search_rejects_inverted_dates():
    tool = DietHistoryContextSearchTool()
    result = await tool.execute(
        user_id="user-a",
        start_date="2026-05-10",
        end_date="2026-05-01",
    )
    assert result.success is False
    assert "end_date" in (result.error or "")
