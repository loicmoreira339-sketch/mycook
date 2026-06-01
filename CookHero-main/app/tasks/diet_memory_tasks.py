"""Celery tasks for diet profile rebuilds."""

from __future__ import annotations

from datetime import date, timedelta

from app.celery_app import celery_app
from app.diet.database.repository import diet_repository
from app.diet.memory.profile_service import diet_profile_service


@celery_app.task(name="app.tasks.diet_memory_tasks.update_user_diet_profile")
def update_user_diet_profile(user_id: str) -> dict:
    import asyncio

    return asyncio.run(diet_profile_service.update_user_profile(user_id))


@celery_app.task(name="app.tasks.diet_memory_tasks.update_all_active_user_profiles")
def update_all_active_user_profiles() -> dict:
    import asyncio

    async def runner() -> dict:
        users = await diet_repository.get_distinct_logged_user_ids_since(date.today() - timedelta(days=30))
        for user_id in users:
            await diet_profile_service.update_user_profile(user_id)
        return {"updated_users": len(users)}

    return asyncio.run(runner())
