"""Celery application for background diet memory jobs."""

from __future__ import annotations

from celery import Celery

from app.config import settings

broker_url = (
    f"redis://:{settings.database.redis.password}@{settings.database.redis.host}:{settings.database.redis.port}/1"
    if settings.database.redis.password
    else f"redis://{settings.database.redis.host}:{settings.database.redis.port}/1"
)
result_backend = broker_url

celery_app = Celery(
    "cookhero",
    broker=broker_url,
    backend=result_backend,
    include=[
        "app.tasks.diet_memory_tasks",
        "app.tasks.memory_cleanup_tasks",
        "app.tasks.weekly_report_tasks",
        "app.tasks.nutrition_trend_tasks",
        "app.tasks.rag_memory_tasks",
    ],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
    result_expires=3600 * 6,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_default_retry_delay=30,
    task_routes={
        "app.tasks.diet_memory_tasks.*": {"queue": "memory_queue"},
        "app.tasks.memory_cleanup_tasks.*": {"queue": "memory_queue"},
        "app.tasks.weekly_report_tasks.*": {"queue": "report_queue"},
        "app.tasks.nutrition_trend_tasks.*": {"queue": "trend_queue"},
        "app.tasks.rag_memory_tasks.*": {"queue": "rag_queue"},
    },
    beat_schedule={
        "update-all-active-user-profiles": {
            "task": "app.tasks.diet_memory_tasks.update_all_active_user_profiles",
            "schedule": 24 * 3600,
        },
        "compute-daily-trends": {
            "task": "app.tasks.nutrition_trend_tasks.compute_all_recent_user_nutrition_trends",
            "schedule": 24 * 3600,
        },
        "expire-old-memories": {
            "task": "app.tasks.memory_cleanup_tasks.expire_old_memories",
            "schedule": 24 * 3600,
        },
        "cleanup-low-value-memories": {
            "task": "app.tasks.memory_cleanup_tasks.cleanup_low_value_memories",
            "schedule": 24 * 3600,
        },
        "generate-all-weekly-reports": {
            "task": "app.tasks.weekly_report_tasks.generate_all_weekly_reports",
            "schedule": 7 * 24 * 3600,
        },
        "sync-memory-vectors": {
            "task": "app.tasks.rag_memory_tasks.sync_memory_vectors",
            "schedule": 24 * 3600,
        },
    },
    task_annotations={
        "*": {
            "soft_time_limit": 240,
            "time_limit": 300,
            "autoretry_for": (Exception,),
            "retry_backoff": True,
            "retry_jitter": True,
            "max_retries": 3,
        }
    },
)
