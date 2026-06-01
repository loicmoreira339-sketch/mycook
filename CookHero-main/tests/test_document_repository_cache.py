from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from app.database.document_repository import DocumentRepository


@pytest.fixture(autouse=True)
def reset_metadata_cache():
    DocumentRepository._global_cache = {}
    DocumentRepository._user_cache = {}
    DocumentRepository._cache_initialized = False
    yield
    DocumentRepository._global_cache = {}
    DocumentRepository._user_cache = {}
    DocumentRepository._cache_initialized = False


def test_global_cache_updates_on_create():
    DocumentRepository._update_cache_on_create(
        dish_name="番茄炒蛋",
        category="家常菜",
        difficulty="easy",
        user_id=None,
    )

    assert DocumentRepository._global_cache["dish_name"] == ["番茄炒蛋"]
    assert DocumentRepository._global_cache["category"] == ["家常菜"]
    assert DocumentRepository._global_cache["difficulty"] == ["easy"]


def test_user_cache_updates_on_create():
    DocumentRepository._update_cache_on_create(
        dish_name="可乐鸡翅",
        category="硬菜",
        difficulty="medium",
        user_id="user-1",
    )

    assert DocumentRepository._user_cache["user-1"]["dish_name"] == ["可乐鸡翅"]
    assert DocumentRepository._user_cache["user-1"]["category"] == ["硬菜"]
    assert DocumentRepository._user_cache["user-1"]["difficulty"] == ["medium"]


@pytest.mark.asyncio
async def test_update_global_document_refreshes_scope_cache(monkeypatch):
    doc = SimpleNamespace(
        id="doc-1",
        dish_name="旧菜名",
        category="旧分类",
        difficulty="old",
        content="content",
    )

    class FakeResult:
        def scalar_one_or_none(self):
            return doc

    class FakeSession:
        async def execute(self, stmt):
            return FakeResult()

        async def flush(self):
            return None

        async def commit(self):
            return None

        async def rollback(self):
            return None

    @asynccontextmanager
    async def fake_session_context():
        yield FakeSession()

    refreshed = {"called": False, "user_id": "sentinel"}

    async def fake_reload_scope_cache(user_id):
        refreshed["called"] = True
        refreshed["user_id"] = user_id

    monkeypatch.setattr("app.database.document_repository.get_session_context", fake_session_context)
    monkeypatch.setattr(DocumentRepository, "_reload_scope_cache", fake_reload_scope_cache)

    updated = await DocumentRepository.update(
        "550e8400-e29b-41d4-a716-446655440000",
        dish_name="新菜名",
    )

    assert updated is doc
    assert doc.dish_name == "新菜名"
    assert refreshed == {"called": True, "user_id": None}


@pytest.mark.asyncio
async def test_delete_global_document_refreshes_global_cache(monkeypatch):
    class FakeResult:
        rowcount = 1

    class FakeSession:
        async def execute(self, stmt):
            return FakeResult()

        async def commit(self):
            return None

        async def rollback(self):
            return None

    @asynccontextmanager
    async def fake_session_context():
        yield FakeSession()

    refreshed = {"called": False, "user_id": "sentinel"}

    async def fake_update_cache_on_delete(user_id=None):
        refreshed["called"] = True
        refreshed["user_id"] = user_id

    monkeypatch.setattr("app.database.document_repository.get_session_context", fake_session_context)
    monkeypatch.setattr(DocumentRepository, "_update_cache_on_delete", fake_update_cache_on_delete)

    deleted = await DocumentRepository.delete("550e8400-e29b-41d4-a716-446655440000")

    assert deleted is True
    assert refreshed == {"called": True, "user_id": None}
