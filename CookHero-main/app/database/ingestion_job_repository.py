from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import select

from app.database.models import IngestionJobModel
from app.database.session import get_session_context


class IngestionJobRepository:
    async def create(
        self,
        *,
        user_id: Optional[str],
        source_type: str,
        source_path: str,
        status: str = "pending",
    ) -> IngestionJobModel:
        async with get_session_context() as session:
            job = IngestionJobModel(
                user_id=uuid.UUID(user_id) if user_id else None,
                source_type=source_type,
                source_path=source_path,
                status=status,
            )
            session.add(job)
            await session.flush()
            return job

    async def update(
        self,
        job_id: str,
        **updates,
    ) -> Optional[IngestionJobModel]:
        async with get_session_context() as session:
            stmt = select(IngestionJobModel).where(IngestionJobModel.id == uuid.UUID(job_id))
            result = await session.execute(stmt)
            job = result.scalar_one_or_none()
            if not job:
                return None
            for key, value in updates.items():
                if hasattr(job, key):
                    setattr(job, key, value)
            if "updated_at" not in updates:
                job.updated_at = datetime.utcnow()
            await session.flush()
            return job


ingestion_job_repository = IngestionJobRepository()
