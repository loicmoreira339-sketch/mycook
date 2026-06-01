"""Repository for event memories and memory-centric queries."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import and_, delete, func, or_, select

from app.database.session import get_session_context
from app.diet.database.models import (
    DietMemoryStatus,
    MemoryWriteAuditModel,
    UserDietMemoryEventModel,
    UserFoodPreferenceModel,
)


class DietMemoryRepository:
    async def create_event(self, **kwargs) -> UserDietMemoryEventModel:
        async with get_session_context() as session:
            event = UserDietMemoryEventModel(**kwargs)
            session.add(event)
            await session.flush()
            await session.refresh(event)
            return event

    async def get_event(self, memory_id: str) -> Optional[UserDietMemoryEventModel]:
        async with get_session_context() as session:
            try:
                memory_uuid = uuid.UUID(memory_id)
            except ValueError:
                return None
            stmt = select(UserDietMemoryEventModel).where(UserDietMemoryEventModel.id == memory_uuid)
            result = await session.execute(stmt)
            return result.scalar_one_or_none()

    async def list_events(
        self,
        *,
        user_id: str,
        memory_type: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[UserDietMemoryEventModel]:
        async with get_session_context() as session:
            stmt = (
                select(UserDietMemoryEventModel)
                .where(UserDietMemoryEventModel.user_id == user_id)
                .order_by(UserDietMemoryEventModel.updated_at.desc(), UserDietMemoryEventModel.created_at.desc())
                .offset(offset)
                .limit(limit)
            )
            if memory_type:
                stmt = stmt.where(UserDietMemoryEventModel.memory_type == memory_type)
            if status:
                stmt = stmt.where(UserDietMemoryEventModel.status == status)
            result = await session.execute(stmt)
            return list(result.scalars().all())

    async def count_events(self, *, user_id: str, status: Optional[str] = None) -> int:
        async with get_session_context() as session:
            stmt = select(func.count(UserDietMemoryEventModel.id)).where(
                UserDietMemoryEventModel.user_id == user_id
            )
            if status:
                stmt = stmt.where(UserDietMemoryEventModel.status == status)
            result = await session.execute(stmt)
            return int(result.scalar() or 0)

    async def get_active_by_normalized_key(
        self, user_id: str, normalized_key: str
    ) -> list[UserDietMemoryEventModel]:
        async with get_session_context() as session:
            stmt = (
                select(UserDietMemoryEventModel)
                .where(
                    and_(
                        UserDietMemoryEventModel.user_id == user_id,
                        UserDietMemoryEventModel.normalized_key == normalized_key,
                        UserDietMemoryEventModel.status == DietMemoryStatus.ACTIVE.value,
                    )
                )
                .order_by(UserDietMemoryEventModel.updated_at.desc())
            )
            result = await session.execute(stmt)
            return list(result.scalars().all())

    async def update_event(
        self, memory_id: str, **kwargs
    ) -> Optional[UserDietMemoryEventModel]:
        async with get_session_context() as session:
            try:
                memory_uuid = uuid.UUID(memory_id)
            except ValueError:
                return None
            stmt = select(UserDietMemoryEventModel).where(UserDietMemoryEventModel.id == memory_uuid)
            result = await session.execute(stmt)
            event = result.scalar_one_or_none()
            if not event:
                return None
            for key, value in kwargs.items():
                if hasattr(event, key):
                    setattr(event, key, value)
            event.updated_at = datetime.utcnow()
            await session.flush()
            await session.refresh(event)
            return event

    async def mark_deleted(self, memory_id: str) -> Optional[UserDietMemoryEventModel]:
        return await self.update_event(
            memory_id,
            status=DietMemoryStatus.DELETED.value,
            updated_at=datetime.utcnow(),
        )

    async def search_active_events(
        self,
        *,
        user_id: str,
        memory_types: Optional[list[str]] = None,
        limit: int = 20,
        query_text: Optional[str] = None,
    ) -> list[UserDietMemoryEventModel]:
        async with get_session_context() as session:
            stmt = (
                select(UserDietMemoryEventModel)
                .where(
                    and_(
                        UserDietMemoryEventModel.user_id == user_id,
                        UserDietMemoryEventModel.status == DietMemoryStatus.ACTIVE.value,
                        or_(
                            UserDietMemoryEventModel.expires_at.is_(None),
                            UserDietMemoryEventModel.expires_at > datetime.utcnow(),
                        ),
                    )
                )
                .order_by(
                    UserDietMemoryEventModel.importance.desc(),
                    UserDietMemoryEventModel.updated_at.desc(),
                )
                .limit(limit)
            )
            if memory_types:
                stmt = stmt.where(UserDietMemoryEventModel.memory_type.in_(memory_types))
            if query_text:
                like = f"%{query_text}%"
                stmt = stmt.where(
                    or_(
                        UserDietMemoryEventModel.content.ilike(like),
                        UserDietMemoryEventModel.normalized_key.ilike(like),
                    )
                )
            result = await session.execute(stmt)
            return list(result.scalars().all())

    async def increment_usage(self, memory_ids: list[str]) -> None:
        if not memory_ids:
            return
        ids: list[uuid.UUID] = []
        for memory_id in memory_ids:
            try:
                ids.append(uuid.UUID(memory_id))
            except ValueError:
                continue
        if not ids:
            return
        async with get_session_context() as session:
            stmt = select(UserDietMemoryEventModel).where(UserDietMemoryEventModel.id.in_(ids))
            result = await session.execute(stmt)
            now = datetime.utcnow()
            for event in result.scalars().all():
                event.use_count += 1
                event.last_used_at = now
                event.updated_at = now
            await session.flush()

    async def expire_events(self, before: datetime) -> list[UserDietMemoryEventModel]:
        async with get_session_context() as session:
            stmt = select(UserDietMemoryEventModel).where(
                and_(
                    UserDietMemoryEventModel.status == DietMemoryStatus.ACTIVE.value,
                    UserDietMemoryEventModel.expires_at.is_not(None),
                    UserDietMemoryEventModel.expires_at < before,
                )
            )
            result = await session.execute(stmt)
            items = list(result.scalars().all())
            for item in items:
                item.status = DietMemoryStatus.EXPIRED.value
                item.updated_at = before
            await session.flush()
            return items

    async def cleanup_low_value_memories(self, before: datetime) -> list[UserDietMemoryEventModel]:
        async with get_session_context() as session:
            stmt = select(UserDietMemoryEventModel).where(
                and_(
                    UserDietMemoryEventModel.importance <= 3,
                    UserDietMemoryEventModel.confidence < 0.4,
                    UserDietMemoryEventModel.use_count == 0,
                    UserDietMemoryEventModel.created_at < before,
                    UserDietMemoryEventModel.status == DietMemoryStatus.ACTIVE.value,
                    ~UserDietMemoryEventModel.source.in_(["user_edit", "conversation"]),
                )
            )
            result = await session.execute(stmt)
            items = list(result.scalars().all())
            for item in items:
                item.status = DietMemoryStatus.ARCHIVED.value
                item.updated_at = datetime.utcnow()
            await session.flush()
            return items

    async def delete_event_hard(self, memory_id: str) -> bool:
        async with get_session_context() as session:
            try:
                memory_uuid = uuid.UUID(memory_id)
            except ValueError:
                return False
            await session.execute(delete(UserDietMemoryEventModel).where(UserDietMemoryEventModel.id == memory_uuid))
            return True

    async def create_audit(self, **kwargs) -> MemoryWriteAuditModel:
        async with get_session_context() as session:
            audit = MemoryWriteAuditModel(**kwargs)
            session.add(audit)
            await session.flush()
            await session.refresh(audit)
            return audit

    async def get_user_profile(self, user_id: str) -> Optional[UserFoodPreferenceModel]:
        async with get_session_context() as session:
            stmt = select(UserFoodPreferenceModel).where(UserFoodPreferenceModel.user_id == user_id)
            result = await session.execute(stmt)
            return result.scalar_one_or_none()


memory_repository = DietMemoryRepository()
