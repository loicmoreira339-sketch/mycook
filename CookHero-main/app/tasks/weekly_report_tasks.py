"""Celery tasks for weekly diet reports."""

from __future__ import annotations

from datetime import date, datetime, timedelta

from app.celery_app import celery_app
from app.diet.database.repository import diet_repository
from app.diet.memory.report_service import weekly_diet_report_service


@celery_app.task(name="app.tasks.weekly_report_tasks.generate_weekly_diet_report")
def generate_weekly_diet_report(user_id: str, week_start: str) -> dict:
    import asyncio

    week_start_date = datetime.strptime(week_start, "%Y-%m-%d").date()
    return asyncio.run(weekly_diet_report_service.generate_weekly_report(user_id, week_start_date))


@celery_app.task(name="app.tasks.weekly_report_tasks.generate_all_weekly_reports")
def generate_all_weekly_reports() -> dict:
    import asyncio

    async def runner() -> dict:
        today = date.today()
        last_week_start = today - timedelta(days=today.weekday() + 7)
        users = await diet_repository.get_distinct_logged_user_ids_since(last_week_start)
        for user_id in users:
            await weekly_diet_report_service.generate_weekly_report(user_id, last_week_start)
        return {"generated_users": len(users), "week_start": last_week_start.isoformat()}

    return asyncio.run(runner())
