"""Redis-backed cache helpers for diet memory and STM."""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta
from typing import Any, Optional

import redis.asyncio as redis

from app.config import settings

logger = logging.getLogger(__name__)


class DietMemoryCache:
    def __init__(self) -> None:
        self.redis_client: Optional[redis.Redis] = None
        try:
            self.redis_client = redis.Redis(
                host=settings.database.redis.host,
                port=settings.database.redis.port,
                db=settings.database.redis.db,
                password=settings.database.redis.password,
                decode_responses=True,
            )
        except Exception as exc:
            logger.warning("Failed to initialize diet memory Redis client: %s", exc)

    @staticmethod
    def stm_key(session_id: str) -> str:
        return f"agent:stm:{session_id}"

    @staticmethod
    def today_context_key(user_id: str, target_date: date) -> str:
        return f"diet:context:today:{user_id}:{target_date.isoformat()}"

    @staticmethod
    def profile_key(user_id: str, profile_version: int) -> str:
        return f"diet:profile:{user_id}:{profile_version}"

    @staticmethod
    def working_memory_profile_key(user_id: str, target_date: date) -> str:
        return f"wm:diet_profile_update:{user_id}:{target_date.isoformat()}"

    @staticmethod
    def working_memory_weekly_report_key(user_id: str, week_start: date) -> str:
        return f"wm:weekly_report:{user_id}:{week_start.isoformat()}"

    @staticmethod
    def profile_lock_key(user_id: str, target_date: date) -> str:
        return f"lock:diet_profile_update:{user_id}:{target_date.isoformat()}"

    @staticmethod
    def memory_write_lock_key(user_id: str, normalized_key: str) -> str:
        return f"lock:memory_write:{user_id}:{normalized_key}"

    async def get_json(self, key: str) -> Optional[dict[str, Any]]:
        if not self.redis_client:
            return None
        try:
            raw = await self.redis_client.get(key)
            return json.loads(raw) if raw else None
        except Exception as exc:
            logger.warning("Redis get failed for %s: %s", key, exc)
            return None

    async def set_json(self, key: str, value: dict[str, Any], ttl_seconds: int) -> bool:
        if not self.redis_client:
            return False
        try:
            await self.redis_client.set(key, json.dumps(value, ensure_ascii=False), ex=ttl_seconds)
            return True
        except Exception as exc:
            logger.warning("Redis set failed for %s: %s", key, exc)
            return False

    async def delete(self, *keys: str) -> None:
        if not self.redis_client or not keys:
            return
        try:
            await self.redis_client.delete(*keys)
        except Exception as exc:
            logger.warning("Redis delete failed for %s: %s", keys, exc)

    async def invalidate_today_context(self, user_id: str, target_date: date) -> None:
        await self.delete(self.today_context_key(user_id, target_date))

    async def invalidate_profile_versions(self, user_id: str, versions: list[int]) -> None:
        keys = [self.profile_key(user_id, version) for version in versions]
        await self.delete(*keys)

    async def acquire_lock(self, key: str, ttl_seconds: int = 60) -> bool:
        if not self.redis_client:
            return True
        try:
            return bool(await self.redis_client.set(key, "1", ex=ttl_seconds, nx=True))
        except Exception as exc:
            logger.warning("Redis lock failed for %s: %s", key, exc)
            return True

    async def release_lock(self, key: str) -> None:
        await self.delete(key)

    @staticmethod
    def seconds_until_day_end(now: Optional[datetime] = None) -> int:
        current = now or datetime.utcnow()
        next_day = datetime.combine(current.date() + timedelta(days=1), datetime.min.time())
        delta = next_day - current
        return max(int(delta.total_seconds()), 60)


diet_memory_cache = DietMemoryCache()
