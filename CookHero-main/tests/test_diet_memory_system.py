from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import pytest

from app.diet.memory.context_packer import ContextPacker
from app.diet.memory.diet_context_builder import DietMemoryContextBuilder
from app.diet.memory.memory_forget_service import MemoryForgetService
from app.diet.memory.memory_retriever import MemoryRetriever
from app.diet.memory.memory_writer import MemoryWriter
from app.diet.memory.profile_service import DietProfileService
from app.diet.memory.schemas import ContextSection, MemoryCandidate


@dataclass
class FakeEvent:
    id: str
    user_id: str
    memory_type: str
    content: str
    normalized_key: str | None = None
    value_json: dict | None = None
    evidence: dict | None = None
    source: str = "conversation"
    confidence: float = 1.0
    importance: int = 5
    status: str = "active"
    valid_from: datetime = field(default_factory=datetime.utcnow)
    expires_at: datetime | None = None
    last_used_at: datetime | None = None
    use_count: int = 0
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "memory_type": self.memory_type,
            "content": self.content,
            "normalized_key": self.normalized_key,
            "value_json": self.value_json or {},
            "evidence": self.evidence or {},
            "source": self.source,
            "confidence": self.confidence,
            "importance": self.importance,
            "status": self.status,
            "valid_from": self.valid_from.isoformat(),
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "last_used_at": self.last_used_at.isoformat() if self.last_used_at else None,
            "use_count": self.use_count,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


class FakeMemoryRepository:
    def __init__(self):
        self.events: dict[str, FakeEvent] = {}
        self.audits: list[dict] = []

    async def get_active_by_normalized_key(self, user_id: str, normalized_key: str):
        return [
            event
            for event in self.events.values()
            if event.user_id == user_id
            and event.normalized_key == normalized_key
            and event.status == "active"
        ]

    async def create_event(self, **kwargs):
        event_id = kwargs.get("id") or f"mem-{len(self.events) + 1}"
        event = FakeEvent(id=event_id, **kwargs)
        self.events[event_id] = event
        return event

    async def create_audit(self, **kwargs):
        self.audits.append(kwargs)
        return kwargs

    async def update_event(self, memory_id: str, **kwargs):
        event = self.events[memory_id]
        for key, value in kwargs.items():
            setattr(event, key, value)
        event.updated_at = datetime.utcnow()
        return event

    async def get_event(self, memory_id: str):
        return self.events.get(memory_id)

    async def search_active_events(self, user_id: str, memory_types=None, limit=20, query_text=None):
        events = [
            event
            for event in self.events.values()
            if event.user_id == user_id and event.status == "active"
        ]
        if memory_types:
            events = [event for event in events if event.memory_type in memory_types]
        return events[:limit]

    async def increment_usage(self, memory_ids: list[str]):
        for memory_id in memory_ids:
            if memory_id in self.events:
                self.events[memory_id].use_count += 1

    async def list_events(self, user_id: str, memory_type=None, status=None, limit=50, offset=0):
        items = [event for event in self.events.values() if event.user_id == user_id]
        if memory_type:
            items = [event for event in items if event.memory_type == memory_type]
        if status:
            items = [event for event in items if event.status == status]
        return items[offset : offset + limit]

    async def count_events(self, user_id: str, status=None):
        items = [event for event in self.events.values() if event.user_id == user_id]
        if status:
            items = [event for event in items if event.status == status]
        return len(items)


class FakeSemanticStore:
    def __init__(self):
        self.saved: dict[str, dict] = {}

    async def upsert_memory(self, **kwargs):
        self.saved[kwargs["memory_id"]] = kwargs
        return True

    async def delete_memory(self, memory_id: str):
        self.saved.pop(memory_id, None)
        return True

    async def search(self, *, user_id: str, query: str, limit: int = 5):
        return [
            value
            for value in self.saved.values()
            if value["user_id"] == user_id
        ][:limit]


class FakeCache:
    def __init__(self):
        self.data = {}

    def memory_write_lock_key(self, user_id: str, normalized_key: str) -> str:
        return f"{user_id}:{normalized_key}"

    async def acquire_lock(self, key: str, ttl_seconds: int = 30):
        return True

    async def release_lock(self, key: str):
        return None

    async def invalidate_today_context(self, user_id: str, target_date: date):
        self.data.pop((user_id, target_date.isoformat()), None)

    async def set_json(self, key: str, value: dict, ttl_seconds: int):
        self.data[key] = value
        return True

    def today_context_key(self, user_id: str, target_date: date):
        return f"today:{user_id}:{target_date.isoformat()}"

    def seconds_until_day_end(self):
        return 3600


@pytest.mark.asyncio
async def test_write_restriction_memory_and_deduplicate(monkeypatch):
    repo = FakeMemoryRepository()
    semantic = FakeSemanticStore()
    cache = FakeCache()
    writer = MemoryWriter()

    import app.diet.memory.memory_writer as writer_module

    monkeypatch.setattr(writer_module, "memory_repository", repo)
    monkeypatch.setattr(writer_module, "semantic_memory_store", semantic)
    monkeypatch.setattr(writer_module, "diet_memory_cache", cache)

    results = await writer.process_conversation_message("user-a", "我不吃香菜", "sess-1")
    assert results[0]["decision"] == "write"
    stored = next(iter(repo.events.values()))
    assert stored.memory_type == "restriction"
    assert stored.normalized_key == "avoid_food:香菜"

    results = await writer.process_conversation_message("user-a", "我不吃香菜", "sess-1")
    assert results[0]["decision"] == "update"
    assert len(repo.events) == 1


@pytest.mark.asyncio
async def test_forget_memory_marks_deleted(monkeypatch):
    repo = FakeMemoryRepository()
    repo.events["mem-1"] = FakeEvent(
        id="mem-1",
        user_id="user-a",
        memory_type="restriction",
        content="用户不吃香菜。",
        normalized_key="avoid_food:香菜",
    )
    semantic = FakeSemanticStore()
    semantic.saved["mem-1"] = {"memory_id": "mem-1", "user_id": "user-a"}

    import app.diet.memory.memory_forget_service as forget_module

    monkeypatch.setattr(forget_module, "memory_repository", repo)
    monkeypatch.setattr(forget_module, "semantic_memory_store", semantic)
    monkeypatch.setattr(forget_module, "diet_memory_cache", FakeCache())

    service = MemoryForgetService()
    result = await service.forget_by_query(user_id="user-a", query="忘记我不吃香菜这件事")
    assert result["deleted"] is True
    assert repo.events["mem-1"].status == "deleted"
    assert "mem-1" not in semantic.saved


@pytest.mark.asyncio
async def test_today_context_builder_recalls_today_logs(monkeypatch):
    builder = DietMemoryContextBuilder()

    import app.diet.memory.diet_context_builder as builder_module

    async def fake_summary(user_id, target_date):
        return {"summary_date": target_date.isoformat(), "total_calories": 980, "total_protein": 42, "total_fat": 20, "total_carbs": 110}

    async def fake_logs(user_id, target_date):
        return [
            {"meal_type": "breakfast", "items": [{"food_name": "豆浆"}, {"food_name": "包子"}]},
            {"meal_type": "lunch", "items": [{"food_name": "牛肉面"}]},
        ]

    async def fake_week_plan(user_id, intent, target_date):
        return []

    async def fake_profile(user_id, intent):
        return {"profile_summary": "用户偏减脂，不吃香菜。", "profile_version": 2}

    async def fake_trends(user_id, intent):
        return []

    async def fake_weekly_report(user_id, intent, target_date):
        return None

    async def fake_events(**kwargs):
        return [{"content": "用户不吃香菜。", "importance": 9, "memory_type": "restriction"}]

    async def fake_semantic(**kwargs):
        return []

    retriever = builder_module.memory_retriever
    monkeypatch.setattr(retriever, "get_today_summary", fake_summary)
    monkeypatch.setattr(retriever, "get_today_logs", fake_logs)
    monkeypatch.setattr(retriever, "retrieve_week_plan", fake_week_plan)
    monkeypatch.setattr(retriever, "retrieve_profile", fake_profile)
    monkeypatch.setattr(retriever, "retrieve_trends", fake_trends)
    monkeypatch.setattr(retriever, "retrieve_weekly_report", fake_weekly_report)
    monkeypatch.setattr(retriever, "retrieve_memory_events", fake_events)
    monkeypatch.setattr(retriever, "retrieve_semantic_memories", fake_semantic)

    context = await builder.build(
        user_id="user-a",
        current_message="我今天吃了什么",
        session_id="sess-1",
        recent_messages=[],
    )
    assert context.intent == "today_log_query"
    assert "breakfast" in context.diet_context_text
    assert "牛肉面" in context.diet_context_text
    assert context.today_summary["total_calories"] == 980


@pytest.mark.asyncio
async def test_meal_recommendation_retrieves_plan_profile_and_events(monkeypatch):
    builder = DietMemoryContextBuilder()
    import app.diet.memory.diet_context_builder as builder_module

    retriever = builder_module.memory_retriever
    monkeypatch.setattr(retriever, "get_today_summary", lambda *args, **kwargs: __import__("asyncio").sleep(0, result={"summary_date": date.today().isoformat(), "total_calories": 1200}))
    monkeypatch.setattr(retriever, "get_today_logs", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=[]))
    monkeypatch.setattr(retriever, "retrieve_week_plan", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=[{"plan_date": date.today().isoformat(), "meal_type": "dinner", "dishes": [{"name": "清炒西兰花"}]}]))
    monkeypatch.setattr(retriever, "retrieve_profile", lambda *args, **kwargs: __import__("asyncio").sleep(0, result={"profile_summary": "用户偏减脂", "profile_version": 3}))
    monkeypatch.setattr(retriever, "retrieve_trends", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=[{"period_type": "7d", "trend_summary": "蛋白质偏低"}]))
    monkeypatch.setattr(retriever, "retrieve_weekly_report", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=None))
    monkeypatch.setattr(retriever, "retrieve_memory_events", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=[{"content": "用户不吃香菜。", "importance": 9, "memory_type": "restriction"}]))
    monkeypatch.setattr(retriever, "retrieve_semantic_memories", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=[]))

    context = await builder.build(
        user_id="user-a",
        current_message="今晚吃什么比较好",
        session_id="sess-1",
        recent_messages=[],
    )
    assert context.intent == "meal_recommendation"
    assert context.week_plan
    assert context.profile_summary == "用户偏减脂"
    assert context.memory_events[0]["content"] == "用户不吃香菜。"


@pytest.mark.asyncio
async def test_recipe_query_does_not_inject_large_today_logs(monkeypatch):
    builder = DietMemoryContextBuilder()
    import app.diet.memory.diet_context_builder as builder_module

    retriever = builder_module.memory_retriever
    monkeypatch.setattr(retriever, "get_today_summary", lambda *args, **kwargs: __import__("asyncio").sleep(0, result={"summary_date": date.today().isoformat(), "total_calories": 1500}))
    monkeypatch.setattr(retriever, "get_today_logs", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=[{"meal_type": "breakfast", "items": [{"food_name": "很多很多食物"}]}]))
    monkeypatch.setattr(retriever, "retrieve_week_plan", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=[]))
    monkeypatch.setattr(retriever, "retrieve_profile", lambda *args, **kwargs: __import__("asyncio").sleep(0, result={"profile_summary": "用户不吃香菜"}))
    monkeypatch.setattr(retriever, "retrieve_trends", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=[]))
    monkeypatch.setattr(retriever, "retrieve_weekly_report", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=None))
    monkeypatch.setattr(retriever, "retrieve_memory_events", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=[{"content": "用户不吃香菜。", "importance": 9, "memory_type": "restriction"}]))
    monkeypatch.setattr(retriever, "retrieve_semantic_memories", lambda *args, **kwargs: __import__("asyncio").sleep(0, result=[]))

    context = await builder.build(
        user_id="user-a",
        current_message="番茄炒蛋怎么做",
        session_id="sess-1",
        recent_messages=[],
    )
    assert context.intent == "recipe_query"
    assert context.today_logs == []
    assert "不吃香菜" in (context.diet_context_text or "")


@pytest.mark.asyncio
async def test_expired_semantic_memory_is_filtered(monkeypatch):
    retriever = MemoryRetriever()

    import app.diet.memory.memory_retriever as retriever_module

    class Semantic:
        async def search(self, **kwargs):
            return [
                {"content": "过期记忆", "expires_at": int((datetime.utcnow() - timedelta(days=1)).timestamp())},
                {"content": "有效记忆", "expires_at": 0},
            ]

    monkeypatch.setattr(retriever_module, "semantic_memory_store", Semantic())
    results = await retriever.retrieve_semantic_memories(
        user_id="user-a", message="我喜欢什么", intent="preference_query"
    )
    assert [item["content"] for item in results] == ["有效记忆"]


@pytest.mark.asyncio
async def test_user_id_isolated_in_forget(monkeypatch):
    repo = FakeMemoryRepository()
    repo.events["mem-1"] = FakeEvent(
        id="mem-1",
        user_id="user-b",
        memory_type="restriction",
        content="用户不吃香菜。",
        normalized_key="avoid_food:香菜",
    )
    import app.diet.memory.memory_forget_service as forget_module

    monkeypatch.setattr(forget_module, "memory_repository", repo)
    monkeypatch.setattr(forget_module, "semantic_memory_store", FakeSemanticStore())
    service = MemoryForgetService()
    deleted = await service.delete_memory(user_id="user-a", memory_id="mem-1")
    assert deleted is False
    assert repo.events["mem-1"].status == "active"


def test_context_packer_respects_budget():
    packer = ContextPacker(default_budget=120)
    result = packer.pack(
        static_messages=[{"role": "system", "content": "固定提示"}],
        dynamic_sections=[
            ContextSection(name="A", text="a" * 80, priority=1),
            ContextSection(name="B", text="b" * 200, priority=2),
        ],
        recent_messages=[{"role": "assistant", "content": "c" * 60}],
        current_message="今晚吃什么",
        budget=120,
    )
    assert result.context_sources
    assert result.token_estimate <= 180
    assert result.truncated_sections


@pytest.mark.asyncio
async def test_diet_context_builder_uses_packed_context(monkeypatch):
    builder = DietMemoryContextBuilder()
    import app.diet.memory.diet_context_builder as builder_module

    async def fake_summary(user_id, target_date):
        return {"summary_date": target_date.isoformat(), "total_calories": 980}

    async def fake_logs(user_id, target_date):
        return [{"meal_type": "breakfast", "items": [{"food_name": "鸡蛋"}]}]

    async def fake_empty(*args, **kwargs):
        return []

    async def fake_none(*args, **kwargs):
        return None

    retriever = builder_module.memory_retriever
    monkeypatch.setattr(retriever, "get_today_summary", fake_summary)
    monkeypatch.setattr(retriever, "get_today_logs", fake_logs)
    monkeypatch.setattr(retriever, "retrieve_week_plan", fake_empty)
    monkeypatch.setattr(retriever, "retrieve_profile", fake_none)
    monkeypatch.setattr(retriever, "retrieve_trends", fake_empty)
    monkeypatch.setattr(retriever, "retrieve_weekly_report", fake_none)
    monkeypatch.setattr(retriever, "retrieve_memory_events", fake_empty)
    monkeypatch.setattr(retriever, "retrieve_semantic_memories", fake_empty)

    class Packed:
        packed_context_text = "packed summary only"
        context_sources = [{"type": "packed", "section": "summary"}]
        truncated_sections = ["today_logs"]
        token_estimate = 88

    monkeypatch.setattr(builder_module.context_packer, "pack", lambda **kwargs: Packed())

    context = await builder.build(
        user_id="user-a",
        current_message="我今天吃了什么",
        session_id="sess-1",
        recent_messages=[],
    )

    assert context.diet_context_text == "packed summary only"
    assert context.context_sources == [{"type": "packed", "section": "summary"}]
    assert context.truncated_sections == ["today_logs"]
    assert context.token_estimate == 88


@pytest.mark.asyncio
async def test_update_user_profile_increments_version(monkeypatch):
    service = DietProfileService()

    import app.diet.memory.profile_service as profile_module

    class Repo:
        def __init__(self):
            self.pref_version = 1
            self.snapshots = []

        async def get_log_items_by_date_range(self, user_id, start_date, end_date):
            class Item:
                def __init__(self, food_name, log_date, meal_type, calories, protein, fat, carbs):
                    self.food_name = food_name
                    self.log_date = log_date
                    self.meal_type = meal_type
                    self.calories = calories
                    self.protein = protein
                    self.fat = fat
                    self.carbs = carbs
            today = date.today()
            return [
                Item("鸡胸肉", today, "lunch", 320, 40, 8, 10),
                Item("鸡蛋", today, "breakfast", 180, 12, 10, 2),
            ]

        async def get_plan_meals_by_date_range(self, user_id, start_date, end_date):
            return []

        async def get_user_preference(self, user_id):
            class Pref:
                avoided_foods = ["香菜"]
                profile_version = 1
            return Pref()

        async def upsert_user_preference(self, user_id, **kwargs):
            class Pref:
                def __init__(self, data):
                    self.data = data
                    self.profile_version = data["profile_version"]
                def to_dict(self):
                    return self.data
            return Pref(kwargs)

        async def create_profile_snapshot(self, **kwargs):
            self.snapshots.append(kwargs)
            return kwargs

        async def create_memory_audit(self, **kwargs):
            return kwargs

    class MemoryRepo:
        async def search_active_events(self, **kwargs):
            return []

    class Semantic:
        async def upsert_memory(self, **kwargs):
            return True

    class Cache(FakeCache):
        def profile_key(self, user_id, profile_version):
            return f"profile:{user_id}:{profile_version}"
        async def invalidate_profile_versions(self, user_id, versions):
            return None

    repo = Repo()
    monkeypatch.setattr(profile_module, "diet_repository", repo)
    monkeypatch.setattr(profile_module, "memory_repository", MemoryRepo())
    monkeypatch.setattr(profile_module, "semantic_memory_store", Semantic())
    monkeypatch.setattr(profile_module, "diet_memory_cache", Cache())

    profile = await service.update_user_profile("user-a", days=30)
    assert profile["profile_version"] == 2
    assert repo.snapshots
