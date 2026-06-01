"""Service layer for managing user-owned knowledge documents."""

import logging
from typing import Dict, List, Optional

from app.database.document_repository import document_repository
from app.database.models import KnowledgeDocumentModel
from app.rag.ingestion.recipe_ingestion_service import recipe_ingestion_service

logger = logging.getLogger(__name__)


class PersonalDocumentService:
    """
    Manages user-owned personal knowledge documents.
    All database operations are delegated to DocumentRepository.
    """
    
    ALLOWED_SOURCES = {"recipes", "tips", "personal"}

    async def create_document(
        self,
        *,
        user_id: str,
        dish_name: Optional[str],
        category: Optional[str],
        difficulty: Optional[str],
        data_source: str,
        content: str,
        file_name: Optional[str] = None,
    ) -> KnowledgeDocumentModel:
        """Create a new personal document."""
        if data_source not in self.ALLOWED_SOURCES:
            raise ValueError(f"data_source must be one of: {', '.join(self.ALLOWED_SOURCES)}")
        parse_result = await recipe_ingestion_service.ingest_personal_markdown(
            user_id=user_id,
            file_name=file_name or f"{dish_name or 'personal_recipe'}.md",
            markdown_text=content,
        )
        updates = {
            "dish_name": dish_name or parse_result.dish_name or "未命名食谱",
            "category": category or parse_result.category or "未分类",
            "difficulty": difficulty or parse_result.difficulty or "unknown",
            "source_type": data_source,
        }
        doc = await document_repository.get_by_source(source=parse_result.source, user_id=user_id)
        if not doc:
            raise RuntimeError("Personal document ingestion completed but document was not found")
        await document_repository.update(str(doc.id), user_id=user_id, **updates)
        doc = await document_repository.get_by_id_for_user(str(doc.id), user_id)
        assert doc is not None

        logger.info("Personal document created id=%s user=%s", doc.id, user_id)
        return doc

    async def get_document(self, user_id: str, document_id: str) -> Optional[dict]:
        """Get a single document by ID for the given user."""
        doc = await document_repository.get_by_id_for_user(document_id, user_id)
        return doc.to_dict() if doc else None

    async def update_document(
        self,
        *,
        user_id: str,
        document_id: str,
        dish_name: Optional[str],
        category: Optional[str],
        difficulty: Optional[str],
        data_source: str,
        content: str,
        file_name: Optional[str] = None,
    ) -> Optional[KnowledgeDocumentModel]:
        """Update an existing document."""
        if data_source not in self.ALLOWED_SOURCES:
            raise ValueError(f"data_source must be one of: {', '.join(self.ALLOWED_SOURCES)}")
        existing = await document_repository.get_by_id_for_user(document_id, user_id)
        if not existing:
            return None
        parse_result = recipe_ingestion_service.parser.parse(
            markdown_text=content,
            source=existing.source,
            source_type="personal",
            source_scope="personal",
            user_id=user_id,
            file_name=file_name or f"{dish_name or existing.dish_name}.md",
            doc_id=document_id,
        )
        await recipe_ingestion_service.ingest_markdown_document(
            markdown_text=content,
            source=existing.source,
            source_type="personal",
            source_scope="personal",
            user_id=user_id,
            file_name=file_name or f"{dish_name or existing.dish_name}.md",
        )
        doc = await document_repository.update(
            document_id,
            user_id=user_id,
            dish_name=dish_name or parse_result.dish_name or existing.dish_name,
            category=category or parse_result.category or existing.category,
            difficulty=difficulty or parse_result.difficulty or existing.difficulty,
            source_type=data_source,
        )
        if not doc:
            return None

        logger.info("Personal document updated id=%s user=%s", doc.id, user_id)
        return doc

    async def delete_document(self, user_id: str, document_id: str) -> bool:
        """Delete a document by ID for the given user."""
        deleted = await recipe_ingestion_service.delete_personal_document(
            user_id=user_id,
            document_id=document_id,
        )
        if deleted:
            logger.info("Personal document deleted id=%s user=%s", document_id, user_id)
        return deleted

    async def list_documents(self, user_id: str, limit: int = 50, offset: int = 0) -> List[dict]:
        """List documents for a user."""
        docs = await document_repository.list_by_user(user_id, limit=limit, offset=offset)
        return [doc.to_dict() for doc in docs]

    def get_available_options(self, user_id: str) -> Dict[str, List[str]]:
        """Get available metadata options (merged global + personal). No DB access."""
        return document_repository.get_metadata_options(user_id)


personal_document_service = PersonalDocumentService()
