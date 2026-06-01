"""Celery tasks for syncing memory vectors."""

from __future__ import annotations

from datetime import date, timedelta

from app.celery_app import celery_app
from app.diet.database.repository import diet_repository
from app.diet.memory.memory_repository import memory_repository
from app.diet.memory.semantic_memory_store import semantic_memory_store


@celery_app.task(name="app.tasks.rag_memory_tasks.sync_memory_vectors")
def sync_memory_vectors() -> dict:
    import asyncio

    async def runner() -> dict:
        synced = 0
        users = await diet_repository.get_distinct_logged_user_ids_since(
            date.today() - timedelta(days=365)
        )
        for user_id in users:
            events = await memory_repository.search_active_events(user_id=user_id, limit=200)
            for event in events:
                if await semantic_memory_store.upsert_memory(
                    memory_id=str(event.id),
                    user_id=event.user_id,
                    memory_event_id=str(event.id),
                    memory_type=event.memory_type,
                    content=event.content,
                    importance=event.importance,
                    confidence=event.confidence,
                    status=event.status,
                    created_at=event.created_at,
                    expires_at=event.expires_at,
                    metadata={"normalized_key": event.normalized_key},
                ):
                    synced += 1
        return {"synced": synced, "users": len(users)}

    return asyncio.run(runner())


@celery_app.task(name="app.tasks.rag_memory_tasks.reindex_user_memory_vectors")
def reindex_user_memory_vectors(user_id: str) -> dict:
    import asyncio

    async def runner() -> dict:
        events = await memory_repository.search_active_events(user_id=user_id, limit=200)
        synced = 0
        for event in events:
            if await semantic_memory_store.upsert_memory(
                memory_id=str(event.id),
                user_id=event.user_id,
                memory_event_id=str(event.id),
                memory_type=event.memory_type,
                content=event.content,
                importance=event.importance,
                confidence=event.confidence,
                status=event.status,
                created_at=event.created_at,
                expires_at=event.expires_at,
                metadata={"normalized_key": event.normalized_key},
            ):
                synced += 1
        return {"user_id": user_id, "synced": synced}

    return asyncio.run(runner())
