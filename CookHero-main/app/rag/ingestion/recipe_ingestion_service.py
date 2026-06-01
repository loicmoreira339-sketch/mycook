from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Protocol

from app.database.document_repository import document_repository
from app.database.ingestion_job_repository import ingestion_job_repository
from app.rag.recipe_parser import MarkdownRecipeParser, RecipeParseResult
from app.services.rag_service import rag_service_instance

logger = logging.getLogger(__name__)


class DocumentRepositoryLike(Protocol):
    async def get_by_source(self, *, source: str, user_id: Optional[str] = None): ...
    async def create(self, **kwargs): ...
    async def update(self, doc_id: str, user_id: Optional[str] = None, **updates): ...
    async def delete(self, doc_id: str, user_id: Optional[str] = None) -> bool: ...


@dataclass
class IngestionSummary:
    job_id: Optional[str]
    document_count: int
    chunk_count: int
    skipped_count: int = 0


class RecipeIngestionService:
    def __init__(
        self,
        *,
        parser: Optional[MarkdownRecipeParser] = None,
        repository: Optional[DocumentRepositoryLike] = None,
        rag_service=rag_service_instance,
        job_repository=ingestion_job_repository,
    ):
        self.parser = parser or MarkdownRecipeParser()
        self.repository = repository or document_repository
        self.rag_service = rag_service
        self.job_repository = job_repository

    async def ingest_howtocook_directory(self, source_path: str) -> IngestionSummary:
        job = await self.job_repository.create(
            user_id=None,
            source_type="howtocook",
            source_path=source_path,
            status="processing",
        )
        document_count = chunk_count = skipped_count = 0
        try:
            for md_file in sorted(Path(source_path).rglob("*.md")):
                summary = await self.ingest_markdown_document(
                    markdown_text=md_file.read_text(encoding="utf-8"),
                    source=str(md_file),
                    source_type="howtocook",
                    source_scope="global",
                    file_name=md_file.name,
                )
                document_count += summary.document_count
                chunk_count += summary.chunk_count
                skipped_count += summary.skipped_count
            await self.job_repository.update(
                str(job.id),
                status="completed",
                document_count=document_count,
                chunk_count=chunk_count,
                finished_at=datetime.utcnow(),
            )
            await document_repository.init_all_metadata_cache(force_reload=True)
        except Exception as exc:
            await self.job_repository.update(
                str(job.id),
                status="failed",
                error_message=str(exc),
                document_count=document_count,
                chunk_count=chunk_count,
                finished_at=datetime.utcnow(),
            )
            raise
        return IngestionSummary(str(job.id), document_count, chunk_count, skipped_count)

    async def ingest_personal_markdown(
        self,
        *,
        user_id: str,
        file_name: str,
        markdown_text: str,
        source: Optional[str] = None,
    ) -> RecipeParseResult:
        summary = await self.ingest_markdown_document(
            markdown_text=markdown_text,
            source=source or f"personal://{user_id}/{file_name}",
            source_type="personal",
            source_scope="personal",
            user_id=user_id,
            file_name=file_name,
        )
        return summary.recipe  # type: ignore[attr-defined]

    async def ingest_markdown_document(
        self,
        *,
        markdown_text: str,
        source: str,
        source_type: str,
        source_scope: str,
        user_id: Optional[str] = None,
        file_name: Optional[str] = None,
    ) -> IngestionSummary:
        recipe = self.parser.parse(
            markdown_text=markdown_text,
            source=source,
            source_type=source_type,
            source_scope=source_scope,
            user_id=user_id,
            file_name=file_name,
        )
        existing = await self.repository.get_by_source(source=source, user_id=user_id)
        if existing and getattr(existing, "content_hash", None) == recipe.content_hash:
            summary = IngestionSummary(None, 0, 0, 1)
            setattr(summary, "recipe", recipe)
            return summary

        if existing:
            await self.rag_service.delete_document_chunks(
                source_name="personal" if source_scope == "personal" else "recipes",
                document_id=str(existing.id),
                user_id=user_id,
            )
            await self.repository.update(
                str(existing.id),
                user_id=user_id,
                dish_name=recipe.dish_name or "未命名食谱",
                category=recipe.category or "未分类",
                difficulty=recipe.difficulty or "unknown",
                data_source="personal" if source_scope == "personal" else "recipes",
                source_type=recipe.source_type,
                source_scope=recipe.source_scope,
                source=recipe.source,
                content_hash=recipe.content_hash,
                recipe_metadata=recipe.recipe_metadata(),
                parse_status="parsed",
                parse_warnings=recipe.parse_warnings,
                content=recipe.raw_markdown,
            )
            recipe = recipe.model_copy(update={"doc_id": str(existing.id)})
        else:
            doc = await self.repository.create(
                doc_id=recipe.doc_id,
                user_id=user_id,
                dish_name=recipe.dish_name or "未命名食谱",
                category=recipe.category or "未分类",
                difficulty=recipe.difficulty or "unknown",
                data_source="personal" if source_scope == "personal" else "recipes",
                source_type=recipe.source_type,
                source_scope=recipe.source_scope,
                source=recipe.source,
                content_hash=recipe.content_hash,
                recipe_metadata=recipe.recipe_metadata(),
                parse_status="parsed",
                parse_warnings=recipe.parse_warnings,
                content=recipe.raw_markdown,
            )
            recipe = recipe.model_copy(update={"doc_id": str(doc.id)})

        chunks = await self.rag_service.index_recipe_document(recipe)
        summary = IngestionSummary(None, 1, len(chunks), 0)
        setattr(summary, "recipe", recipe)
        return summary

    async def delete_personal_document(self, *, user_id: str, document_id: str) -> bool:
        deleted = await self.repository.delete(document_id, user_id)
        if deleted:
            await self.rag_service.delete_document_chunks(
                source_name="personal",
                document_id=document_id,
                user_id=user_id,
            )
        return deleted


recipe_ingestion_service = RecipeIngestionService()
