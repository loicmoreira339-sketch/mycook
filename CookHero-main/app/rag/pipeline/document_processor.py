# app/rag/data_sources/document_processor.py
"""
Unified document processor for RAG pipeline.
Handles chunk splitting and post-processing of retrieved documents.
"""

import logging
import uuid
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter

from app.database.document_repository import document_repository
from app.rag.pipeline.recipe_chunker import recipe_chunker
from app.rag.recipe_parser.schemas import RecipeParseResult

logger = logging.getLogger(__name__)


# Metadata keys required for all documents
REQUIRED_METADATA_KEYS = (
    "chunk_id",
    "doc_id",
    "source",
    "parent_id",
    "dish_name",
    "category",
    "difficulty",
    "is_dish_index",
    "data_source",
    "user_id",
    "source_type",
    "source_scope",
    "chunk_type",
    "sparse_text",
    "ingredients_text",
    "tags_text",
    "allergens_text",
    "prep_time_minutes",
    "cook_time_minutes",
    "total_time_minutes",
    "content_hash",
)


class DocumentProcessor:
    """
    Unified processor for document operations:
    - Splitting documents into chunks
    - Post-processing retrieved chunks (fetching parent documents from DB)
    """

    def __init__(self, headers_to_split_on: List[tuple] | None = None):
        self.headers_to_split_on = headers_to_split_on or [
            ("#", "header_1"),
            ("##", "header_2"),
        ]
        self._splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_to_split_on,
            strip_headers=False,
        )

    def create_chunks(
        self,
        doc_id: str,
        content: str,
        metadata: Dict[str, Any],
    ) -> List[Document]:
        """
        Split a document into chunks for vector indexing.
        
        Args:
            doc_id: The parent document ID (will be stored in chunk metadata as parent_id)
            content: The document content to split
            metadata: Base metadata (will be copied to each chunk)
            
        Returns:
            List of chunk Documents with parent_id set
        """
        chunks: List[Document] = []
        
        # Regular markdown splitting
        md_chunks = self._splitter.split_text(content)
        
        for chunk_doc in md_chunks:
            chunk_metadata = self._clone_metadata(metadata, parent_id=doc_id)
            chunks.append(Document(
                id=str(uuid.uuid4()),
                page_content=chunk_doc.page_content,
                metadata=chunk_metadata,
            ))
        
        return chunks

    def create_recipe_chunks(self, recipe: RecipeParseResult) -> List[Document]:
        """Create recipe-aware chunks from a parsed recipe document."""
        return recipe_chunker.chunk_recipe(recipe)

    async def post_process_retrieval(
        self,
        retrieved_chunks: List[Document],
    ) -> List[Document]:
        """
        Preserve chunk-level retrieval results while enriching missing metadata from
        parent PostgreSQL documents when needed.
        
        Args:
            retrieved_chunks: List of chunk Documents from vector search
            
        Returns:
            List of parent Documents with full content
        """
        if not retrieved_chunks:
            return []

        parent_ids = list(
            {
                chunk.metadata.get("parent_id")
                for chunk in retrieved_chunks
                if chunk.metadata.get("parent_id")
            }
        )
        parent_docs = await document_repository.get_parent_documents(parent_ids)

        final_docs: List[Document] = []
        seen_chunk_ids: set[str] = set()
        for chunk in retrieved_chunks:
            metadata = dict(chunk.metadata or {})
            parent_id = metadata.get("parent_id")
            parent_doc = parent_docs.get(parent_id) if parent_id else None
            if parent_doc:
                for key in ("dish_name", "category", "difficulty", "source", "source_type", "user_id"):
                    metadata.setdefault(key, parent_doc.metadata.get(key))
            metadata.setdefault("doc_id", parent_id)
            metadata.setdefault("chunk_id", chunk.id or str(uuid.uuid4()))
            metadata["matched_text_preview"] = chunk.page_content[:240]

            chunk_id = str(metadata["chunk_id"])
            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)
            final_docs.append(Document(id=chunk_id, page_content=chunk.page_content, metadata=metadata))

        final_docs.sort(
            key=lambda d: (
                d.metadata.get("final_score", 0.0),
                d.metadata.get("rerank_score", 0.0),
                d.metadata.get("retrieval_score", 0.0),
            ),
            reverse=True,
        )

        logger.info("Post-processed %d chunks", len(final_docs))
        return final_docs

    def _clone_metadata(
        self,
        metadata: Dict[str, Any],
        *,
        parent_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Clone metadata and optionally set parent_id."""
        cloned = {key: metadata.get(key) for key in REQUIRED_METADATA_KEYS}
        if parent_id is not None:
            cloned["parent_id"] = parent_id
            cloned.setdefault("doc_id", parent_id)
        cloned.setdefault("chunk_id", str(uuid.uuid4()))
        return cloned

    def _create_index_chunk_content(self, index_metadata: Dict[str, Any]) -> str:
        """
        Creates chunk content for dish index documents.
        Focuses on recommendation keywords for better semantic matching.
        """
        content_parts = ["推荐菜,菜谱列表,菜品,食谱,有哪些菜品推荐"]
        
        source = index_metadata.get("source", "")
        category = index_metadata.get("category", "")
        difficulty = index_metadata.get("difficulty", "")

        if "category" in source and category:
            content_parts.append(f"{category}推荐，")
        elif "difficulty" in source and difficulty:
            content_parts.append(f"{difficulty}难度推荐，")

        content_parts.append("欢迎根据口味挑选合适的菜谱")
        return "".join(content_parts)


# Singleton instance
document_processor = DocumentProcessor()
