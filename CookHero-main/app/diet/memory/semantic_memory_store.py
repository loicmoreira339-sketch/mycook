"""Milvus semantic store for long-term diet memories."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

from app.config import settings
from app.rag.embeddings.embedding_factory import get_embedding_model

logger = logging.getLogger(__name__)


class SemanticMemoryStore:
    COLLECTION_NAME = "cook_hero_user_memory"

    def __init__(self) -> None:
        self._collection: Optional[Collection] = None
        self._embeddings = None
        self._dimension: Optional[int] = None

    @property
    def embeddings(self):
        if self._embeddings is None:
            self._embeddings = get_embedding_model(settings.rag)
        return self._embeddings

    def _connect(self) -> None:
        connection_args: dict[str, Any] = {
            "host": settings.database.milvus.host,
            "port": settings.database.milvus.port,
        }
        if settings.database.milvus.user:
            connection_args["user"] = settings.database.milvus.user
        if settings.database.milvus.password:
            connection_args["password"] = settings.database.milvus.password
        if settings.database.milvus.secure:
            connection_args["secure"] = settings.database.milvus.secure
        connections.connect(alias="diet_memory", **connection_args)

    def _ensure_collection(self) -> Collection:
        if self._collection is not None:
            return self._collection

        self._connect()
        if self._dimension is None:
            self._dimension = len(self.embeddings.embed_query("diet memory dimension probe"))

        if not utility.has_collection(self.COLLECTION_NAME, using="diet_memory"):
            schema = CollectionSchema(
                fields=[
                    FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
                    FieldSchema(name="user_id", dtype=DataType.VARCHAR, max_length=64),
                    FieldSchema(name="memory_event_id", dtype=DataType.VARCHAR, max_length=64),
                    FieldSchema(name="memory_type", dtype=DataType.VARCHAR, max_length=64),
                    FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=4096),
                    FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self._dimension),
                    FieldSchema(name="importance", dtype=DataType.INT64),
                    FieldSchema(name="confidence", dtype=DataType.FLOAT),
                    FieldSchema(name="status", dtype=DataType.VARCHAR, max_length=32),
                    FieldSchema(name="created_at", dtype=DataType.INT64),
                    FieldSchema(name="expires_at", dtype=DataType.INT64),
                    FieldSchema(name="metadata", dtype=DataType.JSON),
                ],
                description="CookHero user semantic memory",
            )
            collection = Collection(
                name=self.COLLECTION_NAME,
                schema=schema,
                using="diet_memory",
            )
            index_params = {
                "metric_type": "IP",
                "index_type": "HNSW",
                "params": {"M": 16, "efConstruction": 200},
            }
            collection.create_index("embedding", index_params=index_params)
            collection.load()
            self._collection = collection
            return collection

        collection = Collection(self.COLLECTION_NAME, using="diet_memory")
        try:
            collection.load()
        except Exception:
            pass
        self._collection = collection
        return collection

    async def upsert_memory(
        self,
        *,
        memory_id: str,
        user_id: str,
        memory_event_id: str,
        memory_type: str,
        content: str,
        importance: int,
        confidence: float,
        status: str,
        created_at: datetime,
        expires_at: Optional[datetime],
        metadata: Optional[dict[str, Any]] = None,
    ) -> bool:
        if not content.strip():
            return False
        try:
            collection = self._ensure_collection()
            await self.delete_memory(memory_id)
            embedding = self.embeddings.embed_query(content)
            collection.insert(
                [
                    [memory_id],
                    [user_id],
                    [memory_event_id],
                    [memory_type],
                    [content[:4096]],
                    [embedding],
                    [importance],
                    [confidence],
                    [status],
                    [int(created_at.timestamp())],
                    [int(expires_at.timestamp()) if expires_at else 0],
                    [metadata or {}],
                ]
            )
            collection.flush()
            return True
        except Exception as exc:
            logger.warning("Failed to upsert semantic memory %s: %s", memory_id, exc)
            return False

    async def delete_memory(self, memory_id: str) -> bool:
        try:
            collection = self._ensure_collection()
            collection.delete(expr=f'id == "{memory_id}"')
            collection.flush()
            return True
        except Exception:
            return False

    async def search(
        self,
        *,
        user_id: str,
        query: str,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        if not query.strip():
            return []
        try:
            collection = self._ensure_collection()
            embedding = self.embeddings.embed_query(query)
            expr = f'user_id == "{user_id}" and status == "active"'
            results = collection.search(
                data=[embedding],
                anns_field="embedding",
                param={"metric_type": "IP", "params": {"ef": 64}},
                limit=limit,
                expr=expr,
                output_fields=[
                    "memory_event_id",
                    "memory_type",
                    "content",
                    "importance",
                    "confidence",
                    "status",
                    "created_at",
                    "expires_at",
                    "metadata",
                ],
            )
            hits = []
            for hit in results[0]:
                entity = hit.entity
                hits.append(
                    {
                        "id": hit.id,
                        "memory_event_id": entity.get("memory_event_id"),
                        "memory_type": entity.get("memory_type"),
                        "content": entity.get("content"),
                        "importance": entity.get("importance"),
                        "confidence": entity.get("confidence"),
                        "status": entity.get("status"),
                        "created_at": entity.get("created_at"),
                        "expires_at": entity.get("expires_at"),
                        "metadata": entity.get("metadata") or {},
                        "similarity": float(hit.score),
                    }
                )
            return hits
        except Exception as exc:
            logger.warning("Failed semantic memory search for user %s: %s", user_id, exc)
            return []


semantic_memory_store = SemanticMemoryStore()
