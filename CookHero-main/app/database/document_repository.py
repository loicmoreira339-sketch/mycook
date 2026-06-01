# app/database/document_repository.py
"""
Repository for knowledge document CRUD operations.
Provides async database access for documents stored in PostgreSQL.
"""

import logging
import uuid
from typing import Any, Dict, List, Optional

from sqlalchemy import delete, select, func
from langchain_core.documents import Document

from app.database.models import KnowledgeDocumentModel
from app.database.session import get_session_context

logger = logging.getLogger(__name__)


class DocumentRepository:
    """
    Repository for managing knowledge documents in PostgreSQL.
    Provides methods to:
    - Get parent documents by their IDs (for post_process_retrieval)
    - CRUD operations for documents
    - Batch operations for ingestion
    - Cached metadata options for efficient retrieval
    """
    
    # Class-level cache for metadata options (loaded once at startup)
    _global_cache: Dict[str, List[str]] = {}  # Global recipes metadata
    _user_cache: Dict[str, Dict[str, List[str]]] = {}  # user_id -> personal metadata
    _cache_initialized: bool = False
    _CACHE_FIELDS = ("dish_name", "category", "difficulty")

    @classmethod
    def _empty_cache_bucket(cls) -> Dict[str, List[str]]:
        return {field_name: [] for field_name in cls._CACHE_FIELDS}

    @classmethod
    def _ensure_cache_structures(cls) -> None:
        if not cls._global_cache:
            cls._global_cache = cls._empty_cache_bucket()
        else:
            for field_name in cls._CACHE_FIELDS:
                cls._global_cache.setdefault(field_name, [])

        if cls._user_cache is None:
            cls._user_cache = {}
        for user_id, bucket in list(cls._user_cache.items()):
            if not bucket:
                cls._user_cache[user_id] = cls._empty_cache_bucket()
                continue
            for field_name in cls._CACHE_FIELDS:
                bucket.setdefault(field_name, [])

    @classmethod
    def _append_cache_value(
        cls,
        cache_bucket: Dict[str, List[str]],
        field_name: str,
        value: Optional[str],
    ) -> None:
        cleaned = (value or "").strip()
        if not cleaned:
            return
        values = list(cache_bucket.get(field_name, []))
        if cleaned not in values:
            values.append(cleaned)
            cache_bucket[field_name] = sorted(values)

    @classmethod
    async def _reload_global_cache(cls) -> None:
        async with get_session_context() as session:
            cls._global_cache = cls._empty_cache_bucket()
            for field_name in cls._CACHE_FIELDS:
                field = getattr(KnowledgeDocumentModel, field_name)
                stmt = select(func.distinct(field)).where(
                    KnowledgeDocumentModel.user_id.is_(None)
                )
                rows = (await session.execute(stmt)).scalars().all()
                cls._global_cache[field_name] = sorted([v for v in rows if v])

    @classmethod
    async def _reload_scope_cache(cls, user_id: Optional[str]) -> None:
        if user_id:
            await cls._update_cache_on_delete(user_id=user_id)
        else:
            await cls._reload_global_cache()
            cls._cache_initialized = True

    @classmethod
    async def init_all_metadata_cache(cls, force_reload: bool = False) -> None:
        """
        Initialize all metadata caches from database. Call once at startup.
        Loads both global recipes and all users' personal documents metadata.
        """
        if cls._cache_initialized and not force_reload:
            return

        cls._ensure_cache_structures()
        async with get_session_context() as session:
            # 1. Load global metadata (user_id is NULL)
            cls._global_cache = cls._empty_cache_bucket()
            for field_name in cls._CACHE_FIELDS:
                field = getattr(KnowledgeDocumentModel, field_name)
                stmt = select(func.distinct(field)).where(
                    KnowledgeDocumentModel.user_id.is_(None)
                )
                rows = (await session.execute(stmt)).scalars().all()
                cls._global_cache[field_name] = sorted([v for v in rows if v])
            
            # 2. Load all user metadata (grouped by user_id)
            cls._user_cache = {}
            for field_name in cls._CACHE_FIELDS:
                field = getattr(KnowledgeDocumentModel, field_name)
                stmt = select(
                    KnowledgeDocumentModel.user_id,
                    func.array_agg(func.distinct(field))
                ).where(
                    KnowledgeDocumentModel.user_id.is_not(None)
                ).group_by(KnowledgeDocumentModel.user_id)
                
                rows = (await session.execute(stmt)).all()
                for user_uuid, values in rows:
                    user_id = str(user_uuid)
                    if user_id not in cls._user_cache:
                        cls._user_cache[user_id] = cls._empty_cache_bucket()
                    cls._user_cache[user_id][field_name] = sorted([v for v in (values or []) if v])
        
        cls._cache_initialized = True
        logger.info(
            "Metadata cache initialized: global(%d dishes, %d categories, %d difficulties), %d users",
            len(cls._global_cache.get("dish_name", [])),
            len(cls._global_cache.get("category", [])),
            len(cls._global_cache.get("difficulty", [])),
            len(cls._user_cache),
        )

    @classmethod
    def _update_cache_on_create(
        cls,
        dish_name: str,
        category: str,
        difficulty: str,
        user_id: Optional[str] = None,
    ) -> None:
        """Incrementally update metadata cache when a document is created."""
        cls._ensure_cache_structures()
        if user_id:
            # Update user-specific cache
            if user_id not in cls._user_cache:
                cls._user_cache[user_id] = cls._empty_cache_bucket()
            user_cache = cls._user_cache[user_id]
            cls._append_cache_value(user_cache, "dish_name", dish_name)
            cls._append_cache_value(user_cache, "category", category)
            cls._append_cache_value(user_cache, "difficulty", difficulty)
        else:
            cls._append_cache_value(cls._global_cache, "dish_name", dish_name)
            cls._append_cache_value(cls._global_cache, "category", category)
            cls._append_cache_value(cls._global_cache, "difficulty", difficulty)
        cls._cache_initialized = True

    @classmethod
    async def _update_cache_on_delete(
        cls,
        user_id: Optional[str] = None,
    ) -> None:
        """Update metadata cache when a document is deleted by reloading the affected cache."""
        cls._ensure_cache_structures()
        if user_id:
            # Reload user cache
            async with get_session_context() as session:
                user_uuid = uuid.UUID(user_id)
                user_cache = cls._empty_cache_bucket()
                for field_name in cls._CACHE_FIELDS:
                    field = getattr(KnowledgeDocumentModel, field_name)
                    stmt = select(func.distinct(field)).where(
                        KnowledgeDocumentModel.user_id == user_uuid
                    )
                    rows = (await session.execute(stmt)).scalars().all()
                    user_cache[field_name] = sorted([v for v in rows if v])
                cls._user_cache[user_id] = user_cache
        else:
            await cls._reload_global_cache()
        cls._cache_initialized = True

    @classmethod
    def get_metadata_options(cls, user_id: Optional[str] = None) -> Dict[str, List[str]]:
        """
        Get merged metadata options (no database access).
        Merges global cache with user-specific cache if user_id is provided.
        """
        cls._ensure_cache_structures()
        if not user_id:
            return cls._global_cache.copy()
        
        # Merge global and user metadata
        user_meta = cls._user_cache.get(user_id, {})
        merged = {}
        for key in ("dish_name", "category", "difficulty"):
            global_values = set(cls._global_cache.get(key, []))
            user_values = set(user_meta.get(key, []))
            merged[key] = sorted(global_values | user_values)
        
        return merged

    @classmethod
    def get_metadata_for_filter(cls, user_id: Optional[str] = None) -> Dict[str, Dict[str, List[str]]]:
        """
        Get metadata catalog for filter extraction (no database access).
        Returns data grouped by source: 'Global Recipes' and 'Personal Documents'.
        """
        cls._ensure_cache_structures()
        result: Dict[str, Dict[str, List[str]]] = {}
        
        # Always include global recipes
        if cls._global_cache:
            result["Global Recipes"] = cls._global_cache.copy()
        
        # Include user's personal documents if provided
        if user_id:
            user_meta = cls._user_cache.get(user_id, {})
            if user_meta and any(user_meta.values()):
                result["Personal Documents"] = user_meta.copy()
        
        return result

    @staticmethod
    async def get_by_id(doc_id: str) -> Optional[KnowledgeDocumentModel]:
        """Get a single document by its ID."""
        try:
            doc_uuid = uuid.UUID(doc_id)
        except (TypeError, ValueError):
            return None

        async with get_session_context() as session:
            stmt = select(KnowledgeDocumentModel).where(
                KnowledgeDocumentModel.id == doc_uuid
            )
            result = await session.execute(stmt)
            return result.scalar_one_or_none()

    @staticmethod
    async def get_by_id_for_user(doc_id: str, user_id: str) -> Optional[KnowledgeDocumentModel]:
        """Get a single document by ID, scoped to a specific user."""
        try:
            doc_uuid = uuid.UUID(doc_id)
            user_uuid = uuid.UUID(user_id)
        except (TypeError, ValueError):
            return None

        async with get_session_context() as session:
            stmt = select(KnowledgeDocumentModel).where(
                KnowledgeDocumentModel.id == doc_uuid,
                KnowledgeDocumentModel.user_id == user_uuid,
            )
            result = await session.execute(stmt)
            return result.scalar_one_or_none()

    @staticmethod
    async def get_by_ids(doc_ids: List[str]) -> Dict[str, KnowledgeDocumentModel]:
        """
        Get multiple documents by their IDs.
        Returns a dict mapping doc_id -> document for easy lookup.
        """
        if not doc_ids:
            return {}

        try:
            doc_uuids = [uuid.UUID(doc_id) for doc_id in doc_ids]
        except (TypeError, ValueError):
            logger.warning("Invalid document ID format in get_by_ids")
            return {}

        async with get_session_context() as session:
            stmt = select(KnowledgeDocumentModel).where(
                KnowledgeDocumentModel.id.in_(doc_uuids)
            )
            result = await session.execute(stmt)
            docs = result.scalars().all()
            return {str(doc.id): doc for doc in docs}

    @staticmethod
    async def get_parent_documents(parent_ids: List[str]) -> Dict[str, Document]:
        """
        Get parent documents by their IDs and convert to LangChain Documents.
        Used by post_process_retrieval to restore full document content.
        """
        if not parent_ids:
            return {}

        doc_models = await DocumentRepository.get_by_ids(parent_ids)
        
        result = {}
        for doc_id, model in doc_models.items():
            result[doc_id] = Document(
                id=doc_id,
                page_content=model.content,
                metadata=model.to_metadata(),
            )
        return result

    @staticmethod
    async def create(
        *,
        doc_id: Optional[str] = None,
        user_id: Optional[str] = None,
        dish_name: str,
        category: str,
        difficulty: str,
        data_source: str,
        source_type: str,
        source_scope: str = "global",
        source: str,
        is_dish_index: bool = False,
        content: str,
        content_hash: Optional[str] = None,
        recipe_metadata: Optional[Dict[str, Any]] = None,
        parse_status: Optional[str] = None,
        parse_warnings: Optional[List[str]] = None,
    ) -> KnowledgeDocumentModel:
        """Create a new document."""
        async with get_session_context() as session:
            doc = KnowledgeDocumentModel(
                id=uuid.UUID(doc_id) if doc_id else uuid.uuid4(),
                user_id=uuid.UUID(user_id) if user_id else None,
                dish_name=dish_name.strip(),
                category=category.strip(),
                difficulty=difficulty.strip(),
                data_source=data_source,
                source_type=source_type,
                source_scope=source_scope,
                source=source,
                is_dish_index=is_dish_index,
                content_hash=content_hash,
                recipe_metadata=recipe_metadata,
                parse_status=parse_status,
                parse_warnings=parse_warnings,
                content=content,
            )
            session.add(doc)
            await session.flush()
            logger.info("Created document id=%s dish_name=%s", doc.id, dish_name)
            
            # Update metadata cache
            DocumentRepository._update_cache_on_create(
                dish_name=dish_name.strip(),
                category=category.strip(),
                difficulty=difficulty.strip(),
                user_id=user_id,
            )
            
            return doc

    @staticmethod
    async def create_batch(documents: List[Dict]) -> List[KnowledgeDocumentModel]:
        """
        Batch create multiple documents.
        Each dict should contain: doc_id, user_id (optional), dish_name, category,
        difficulty, data_source, source_type, source, is_dish_index, content
        """
        if not documents:
            return []

        async with get_session_context() as session:
            models = []
            for doc_data in documents:
                doc = KnowledgeDocumentModel(
                    id=uuid.UUID(doc_data["doc_id"]) if doc_data.get("doc_id") else uuid.uuid4(),
                    user_id=uuid.UUID(doc_data["user_id"]) if doc_data.get("user_id") else None,
                    dish_name=doc_data["dish_name"].strip(),
                    category=doc_data["category"].strip(),
                    difficulty=doc_data["difficulty"].strip(),
                    data_source=doc_data["data_source"],
                    source_type=doc_data["source_type"],
                    source_scope=doc_data.get("source_scope", "global"),
                    source=doc_data["source"],
                    is_dish_index=doc_data.get("is_dish_index", False),
                    content_hash=doc_data.get("content_hash"),
                    recipe_metadata=doc_data.get("recipe_metadata"),
                    parse_status=doc_data.get("parse_status"),
                    parse_warnings=doc_data.get("parse_warnings"),
                    content=doc_data["content"],
                )
                session.add(doc)
                models.append(doc)
            
            await session.flush()
            logger.info("Batch created %d documents", len(models))
            await DocumentRepository.init_all_metadata_cache(force_reload=True)
            return models

    @classmethod
    async def update(
        cls,
        doc_id: str,
        user_id: Optional[str] = None,
        **updates
    ) -> Optional[KnowledgeDocumentModel]:
        """Update an existing document. Only updates provided fields."""
        try:
            doc_uuid = uuid.UUID(doc_id)
            user_uuid = uuid.UUID(user_id) if user_id else None
        except (TypeError, ValueError):
            return None

        async with get_session_context() as session:
            # Build query - for personal docs, also filter by user_id
            stmt = select(KnowledgeDocumentModel).where(
                KnowledgeDocumentModel.id == doc_uuid
            )
            if user_uuid:
                stmt = stmt.where(KnowledgeDocumentModel.user_id == user_uuid)
            
            result = await session.execute(stmt)
            doc = result.scalar_one_or_none()
            
            if not doc:
                return None
            
            # Update fields
            cache_relevant_change = False
            for key, value in updates.items():
                if hasattr(doc, key) and value is not None:
                    if isinstance(value, str):
                        value = value.strip()
                    if key in cls._CACHE_FIELDS and getattr(doc, key) != value:
                        cache_relevant_change = True
                    setattr(doc, key, value)
            
            await session.flush()
            if cache_relevant_change:
                await cls._reload_scope_cache(user_id)
            logger.info("Updated document id=%s", doc_id)
            return doc

    @staticmethod
    async def delete(doc_id: str, user_id: Optional[str] = None) -> bool:
        """Delete a document by ID. For personal docs, also requires user_id."""
        try:
            doc_uuid = uuid.UUID(doc_id)
            user_uuid = uuid.UUID(user_id) if user_id else None
        except (TypeError, ValueError):
            return False

        async with get_session_context() as session:
            stmt = delete(KnowledgeDocumentModel).where(
                KnowledgeDocumentModel.id == doc_uuid
            )
            if user_uuid:
                stmt = stmt.where(KnowledgeDocumentModel.user_id == user_uuid)
            
            result = await session.execute(stmt)
            deleted = result.rowcount > 0  # type: ignore
            
        if deleted:
            logger.info("Deleted document id=%s", doc_id)
            # Update metadata cache
            await DocumentRepository._update_cache_on_delete(
                user_id=user_id,
            )
            
        return deleted

    @staticmethod
    async def delete_by_data_source(data_source: str) -> int:
        """Delete all documents with a specific data_source. Used for re-ingestion."""
        async with get_session_context() as session:
            stmt = delete(KnowledgeDocumentModel).where(
                KnowledgeDocumentModel.data_source == data_source
            )
            result = await session.execute(stmt)
            count = result.rowcount  # type: ignore
            logger.info("Deleted %d documents with data_source=%s", count, data_source)
        await DocumentRepository.init_all_metadata_cache(force_reload=True)
        return count

    @staticmethod
    async def get_by_source(
        *,
        source: str,
        user_id: Optional[str] = None,
    ) -> Optional[KnowledgeDocumentModel]:
        async with get_session_context() as session:
            stmt = select(KnowledgeDocumentModel).where(KnowledgeDocumentModel.source == source)
            if user_id:
                stmt = stmt.where(KnowledgeDocumentModel.user_id == uuid.UUID(user_id))
            else:
                stmt = stmt.where(KnowledgeDocumentModel.user_id.is_(None))
            result = await session.execute(stmt)
            return result.scalar_one_or_none()

    @staticmethod
    async def list_by_user(
        user_id: str,
        limit: int = 50,
        offset: int = 0
    ) -> List[KnowledgeDocumentModel]:
        """List personal documents for a user."""
        try:
            user_uuid = uuid.UUID(user_id)
        except (TypeError, ValueError):
            return []

        async with get_session_context() as session:
            stmt = (
                select(KnowledgeDocumentModel)
                .where(KnowledgeDocumentModel.user_id == user_uuid)
                .order_by(KnowledgeDocumentModel.updated_at.desc())
                .limit(limit)
                .offset(offset)
            )
            result = await session.execute(stmt)
            return list(result.scalars().all())

    @staticmethod
    async def count_by_data_source(data_source: str) -> int:
        """Count documents by data_source."""
        async with get_session_context() as session:
            stmt = select(func.count()).where(
                KnowledgeDocumentModel.data_source == data_source
            )
            result = await session.execute(stmt)
            return result.scalar() or 0

    @staticmethod
    async def list_for_matching(user_id: Optional[str] = None) -> List[KnowledgeDocumentModel]:
        """Load recipe documents for exact/alias candidate matching."""
        async with get_session_context() as session:
            stmt = select(KnowledgeDocumentModel).where(KnowledgeDocumentModel.is_dish_index.is_(False))
            if user_id:
                try:
                    stmt = stmt.where(KnowledgeDocumentModel.user_id == uuid.UUID(user_id))
                except (TypeError, ValueError):
                    return []
            else:
                stmt = stmt.where(KnowledgeDocumentModel.user_id.is_(None))
            result = await session.execute(stmt)
            return list(result.scalars().all())


# Singleton instance for convenience
document_repository = DocumentRepository()
