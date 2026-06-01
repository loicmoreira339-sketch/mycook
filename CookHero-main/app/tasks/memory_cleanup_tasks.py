"""Celery tasks for forgetting and cleanup."""

from __future__ import annotations

from app.celery_app import celery_app
from app.diet.memory.memory_forget_service import memory_forget_service


@celery_app.task(name="app.tasks.memory_cleanup_tasks.expire_old_memories")
def expire_old_memories() -> dict:
    import asyncio

    ids = asyncio.run(memory_forget_service.expire_old_memories())
    return {"expired_count": len(ids), "ids": ids}


@celery_app.task(name="app.tasks.memory_cleanup_tasks.cleanup_low_value_memories")
def cleanup_low_value_memories() -> dict:
    import asyncio

    ids = asyncio.run(memory_forget_service.cleanup_low_value_memories())
    return {"archived_count": len(ids), "ids": ids}
