"""User-driven deletion and expiry flows for diet memory."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Optional

from app.diet.memory.memory_cache import diet_memory_cache
from app.diet.memory.memory_repository import memory_repository
from app.diet.memory.semantic_memory_store import semantic_memory_store


class MemoryForgetService:
    async def delete_memory(self, *, user_id: str, memory_id: str, source_type: str = "user_edit") -> bool:
        event = await memory_repository.get_event(memory_id)
        if not event or event.user_id != user_id:
            return False
        await memory_repository.update_event(memory_id, status="deleted", updated_at=datetime.utcnow())
        await semantic_memory_store.delete_memory(memory_id)
        await memory_repository.create_audit(
            user_id=user_id,
            source_type=source_type,
            source_id=memory_id,
            candidate_text=event.content,
            filter_stage="system",
            decision="delete",
            memory_type=event.memory_type,
            reason="user deleted memory",
            created_memory_id=event.id,
        )
        return True

    def parse_forget_query(self, query: str) -> Optional[str]:
        text = (query or "").strip()
        match = re.search(r"忘记我不吃(?P<food>[\u4e00-\u9fa5A-Za-z0-9]+?)(这件事|这个偏好|吧|了|$)", text)
        if match:
            return f"avoid_food:{match.group('food')}"
        match = re.search(r"忘记.*少油", text)
        if match:
            return "preference:less_oil"
        return None

    async def forget_by_query(self, *, user_id: str, query: str) -> dict:
        normalized_key = self.parse_forget_query(query)
        if not normalized_key:
            return {"deleted": False, "reason": "unable to parse memory key"}
        events = await memory_repository.get_active_by_normalized_key(user_id, normalized_key)
        if not events:
            return {"deleted": False, "reason": "memory not found"}
        for event in events:
            await self.delete_memory(user_id=user_id, memory_id=str(event.id), source_type="conversation")
        return {"deleted": True, "normalized_key": normalized_key, "count": len(events)}

    async def expire_old_memories(self) -> list[str]:
        expired = await memory_repository.expire_events(datetime.utcnow())
        for event in expired:
            await semantic_memory_store.delete_memory(str(event.id))
            await memory_repository.create_audit(
                user_id=event.user_id,
                source_type="analysis",
                source_id=str(event.id),
                candidate_text=event.content,
                filter_stage="system",
                decision="expire",
                memory_type=event.memory_type,
                reason="expires_at reached",
                created_memory_id=event.id,
            )
        return [str(item.id) for item in expired]

    async def cleanup_low_value_memories(self) -> list[str]:
        archived = await memory_repository.cleanup_low_value_memories(
            before=datetime.utcnow() - timedelta(days=90)
        )
        for event in archived:
            await semantic_memory_store.delete_memory(str(event.id))
            await memory_repository.create_audit(
                user_id=event.user_id,
                source_type="analysis",
                source_id=str(event.id),
                candidate_text=event.content,
                filter_stage="system",
                decision="archive",
                memory_type=event.memory_type,
                reason="low value cleanup",
                created_memory_id=event.id,
            )
        return [str(item.id) for item in archived]


memory_forget_service = MemoryForgetService()
