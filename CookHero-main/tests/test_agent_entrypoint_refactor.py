from types import SimpleNamespace

import pytest

from app.agent.tools.common import knowledge_base_search as knowledge_base_search_module
from app.agent.tools.common.knowledge_base_search import KnowledgeBaseSearchTool
from app.main import app


def test_agent_chat_is_only_chat_entrypoint():
    route_paths = {route.path for route in app.routes}

    assert "/api/v1/agent/chat" in route_paths
    assert "/api/v1/conversation" not in route_paths
    assert "/api/v1/conversation/{conversation_id}" not in route_paths


@pytest.mark.asyncio
async def test_knowledge_base_search_delegates_to_rag_service(monkeypatch):
    captured = {}

    async def fake_retrieve(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            rewritten_query="番茄炒蛋 做法",
            context="步骤一：炒蛋",
            sources=[{"type": "rag", "info": "番茄炒蛋"}],
            documents=[{"id": "doc-1"}],
        )

    monkeypatch.setattr(
        knowledge_base_search_module,
        "rag_service_instance",
        SimpleNamespace(retrieve=fake_retrieve),
    )

    result = await KnowledgeBaseSearchTool().execute(
        query="番茄炒蛋怎么做",
        user_id="user-1",
        conversation_id="session-1",
    )

    assert result.success is True
    assert captured == {
        "query": "番茄炒蛋怎么做",
        "skip_rewrite": False,
        "user_id": "user-1",
        "conversation_id": "session-1",
    }
    assert result.data["context"] == "步骤一：炒蛋"
    assert result.data["sources"] == [{"type": "rag", "info": "番茄炒蛋"}]
