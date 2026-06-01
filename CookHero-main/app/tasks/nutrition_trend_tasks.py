"""Celery tasks for nutrition trend computation."""

from __future__ import annotations

from datetime import date, timedelta

from app.celery_app import celery_app
from app.diet.database.repository import diet_repository
from app.diet.memory.trend_service import nutrition_trend_service


@celery_app.task(name="app.tasks.nutrition_trend_tasks.compute_user_nutrition_trends")
def compute_user_nutrition_trends(user_id: str) -> list[dict]:
    import asyncio

    return asyncio.run(nutrition_trend_service.compute_user_nutrition_trends(user_id))


@celery_app.task(name="app.tasks.nutrition_trend_tasks.compute_all_recent_user_nutrition_trends")
def compute_all_recent_user_nutrition_trends() -> dict:
    import asyncio

    async def runner() -> dict:
        users = await diet_repository.get_distinct_logged_user_ids_since(date.today() - timedelta(days=90))
        for user_id in users:
            await nutrition_trend_service.compute_user_nutrition_trends(user_id)
        return {"updated_users": len(users)}

    return asyncio.run(runner())
