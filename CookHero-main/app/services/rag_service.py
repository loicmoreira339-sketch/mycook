# app/services/rag_service.py
"""
RAG Service - Orchestrates the RAG pipeline for knowledge retrieval and response generation.
All documents are stored in PostgreSQL and Milvus, no in-memory document storage.
"""

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter

from app.config import (
    DefaultRAGConfig,
    RAGConfig,
    settings,
)
from app.database.document_repository import document_repository
from app.rag.cache import CacheManager
from app.rag.embeddings.embedding_factory import get_embedding_model
from app.rag.pipeline.document_processor import document_processor
from app.rag.pipeline.generation import GenerationIntegrationModule
from app.rag.pipeline.metadata_filter import MetadataFilterExtractor
from app.rag.pipeline.alias_normalizer import (
    canonicalize_text,
    expand_alias_variants,
    extract_query_ingredients,
    ingredient_overlap,
)
from app.rag.pipeline.recipe_query_classifier import RecipeQueryClassifier, RecipeQueryIntent
from app.rag.pipeline.retrieval import RetrievalOptimizationModule
from app.rag.pipeline.sparse_utils import build_sparse_query
from app.rag.rerankers.base import BaseReranker
from app.rag.recipe_parser.schemas import RecipeParseResult
from app.rag.vector_stores.vector_store_factory import get_vector_store, inspect_collection_schema

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Result of RAG retrieval operation."""

    original_query: str
    rewritten_query: str
    context: str
    documents: List[Document]
    sources: List[Dict]
    diagnostics: Dict | None = None


class RAGService:
    """
    Orchestrates the entire RAG pipeline.

    Provides the main interface:
    - retrieve() - Query rewriting and retrieval, returns context
    """

    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(RAGService, cls).__new__(cls)
        return cls._instance

    def __init__(self, config: RAGConfig | None = None):
        if hasattr(self, "_initialized") and self._initialized:
            return

        logger.info("Initializing RAGService")
        self.config = config or DefaultRAGConfig
        self.db_config = settings.database
        self.embeddings = get_embedding_model(self.config)

        self.retrieval_modules: Dict[str, RetrievalOptimizationModule] = {}
        self.reranker: BaseReranker | None = None
        self._reranker_cache: Dict[str, BaseReranker | None] = {}

        # Initialize vector store connections (no local file loading)
        self._init_vector_stores()

        self.generation_module = GenerationIntegrationModule(llm_type="fast")
        self.query_classifier = RecipeQueryClassifier()

        self.metadata_filter_extractor = MetadataFilterExtractor(llm_type="fast")

        if self.config.reranker.enabled:
            self.reranker = self._create_reranker(self.config.reranker.type)

        # Initialize cache manager if enabled
        self.cache_manager: CacheManager | None = None
        if self.config.cache.enabled:
            self.cache_manager = CacheManager(
                redis_host=self.db_config.redis.host,
                redis_port=self.db_config.redis.port,
                redis_db=self.db_config.redis.db,
                redis_password=self.db_config.redis.password,
                ttl=self.config.cache.ttl,
                similarity_threshold=self.config.cache.similarity_threshold,
                embeddings=self.embeddings,
                l2_enabled=self.config.cache.l2_enabled,
                vector_host=self.db_config.milvus.host,
                vector_port=self.db_config.milvus.port,
                vector_collection=self.config.cache.vector_collection,
                vector_user=self.db_config.milvus.user,
                vector_password=self.db_config.milvus.password,
                vector_secure=self.db_config.milvus.secure,
            )
            logger.info("Cache manager enabled")
        else:
            logger.info("Caching disabled")

        # Markdown splitter for personal documents
        self._md_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "header_1"), ("##", "header_2")],
            strip_headers=False,
        )

        self._initialized = True
        logger.info("RAGService initialized")

    def _init_vector_stores(self):
        """Initialize connections to Milvus vector stores."""
        logger.info("Initializing vector store connections")

        for name in ("recipes", "personal"):
            try:
                self._connect_vector_store(name, force_rebuild=False)
            except Exception as e:
                logger.warning("Failed to connect to %s collection: %s", name, e)

    def _connect_vector_store(self, source_name: str, *, force_rebuild: bool) -> None:
        collection = self.config.vector_store.collection_names.get(source_name)
        if not collection:
            return
        vector_store = get_vector_store(
            milvus_config=self.db_config.milvus,
            collection_name=collection,
            embeddings=self.embeddings,
            chunks=[],
            force_rebuild=force_rebuild,
        )
        self.retrieval_modules[source_name] = RetrievalOptimizationModule(
            vectorstore=vector_store,
            score_threshold=self.config.retrieval.score_threshold,
            default_ranker_type=self.config.retrieval.ranker_type,
            default_ranker_weights=self.config.retrieval.ranker_weights,
        )
        logger.info("Connected to %s collection: %s", source_name, collection)

    def rebuild_vector_store(self, source_name: str) -> dict:
        self._connect_vector_store(source_name, force_rebuild=True)
        collection = self.config.vector_store.collection_names.get(source_name)
        if not collection:
            raise ValueError(f"Unknown vector store source: {source_name}")
        return inspect_collection_schema(self.db_config.milvus, collection)

    # =========================================================================
    # Public API
    # =========================================================================

    async def retrieve(
        self,
        query: str,
        use_intelligent_ranker: bool | None = True,
        skip_rewrite: bool = False,
        skip_metadata_filter: bool = False,
        user_id: str | None = None,
        conversation_id: str | None = None,
        top_k: int | None = None,
        fetch_k: int | None = None,
        retrieval_mode: str | None = None,
        use_reranker: bool | None = None,
        reranker_type: str | None = None,
        use_final_score: bool | None = None,
        ranker_weights: list[float] | None = None,
        disable_cache: bool = False,
        cache_namespace: str | None = None,
    ) -> RetrievalResult:
        """Perform query rewriting and retrieval only, without LLM generation."""
        if not self.retrieval_modules:
            raise RuntimeError("RAG Service is not properly initialized.")

        logger.info("retrieval start query='%s'", query[:80])

        # Query rewriting
        rewritten_query = (
            query
            if skip_rewrite
            else await self.generation_module.rewrite_query(
                query, user_id=user_id, conversation_id=conversation_id
            )
        )

        query_profile = self.query_classifier.classify(query)
        query_profile.filters["raw_query"] = rewritten_query
        query_profile.filters["query_ingredients"] = extract_query_ingredients(rewritten_query)
        # Metadata filter extraction (from cached metadata, no DB access)
        metadata_expression = None
        if not skip_metadata_filter:
            filter_catalog = document_repository.get_metadata_for_filter(user_id)
            metadata_expression = (
                await self.metadata_filter_extractor.build_filter_expression(
                    query, filter_catalog, user_id, conversation_id
                )
            )

        # Execute retrieval across all sources
        source_names = self._select_sources(query_profile, user_id)
        effective_top_k = top_k or self.config.retrieval.top_k
        effective_use_intelligent_ranker = (
            True if use_intelligent_ranker is None else use_intelligent_ranker
        )
        effective_use_reranker = (
            self.config.reranker.enabled if use_reranker is None else use_reranker
        )
        effective_use_final_score = use_final_score is not False
        candidate_top_k = fetch_k or (effective_top_k * 8)
        effective_cache_namespace = self._build_cache_namespace(
            top_k=effective_top_k,
            fetch_k=candidate_top_k,
            skip_rewrite=skip_rewrite,
            retrieval_mode=retrieval_mode,
            use_intelligent_ranker=effective_use_intelligent_ranker,
            use_reranker=effective_use_reranker,
            reranker_type=reranker_type,
            use_final_score=effective_use_final_score,
            ranker_weights=ranker_weights,
            cache_namespace=cache_namespace,
        )
        all_retrieved_docs, retrieval_traces = await self._execute_retrieval(
            rewritten_query,
            effective_top_k,
            candidate_top_k,
            effective_use_intelligent_ranker,
            metadata_expression,
            query_profile,
            user_id,
            source_names,
            retrieval_mode=retrieval_mode,
            ranker_weights=ranker_weights,
            disable_cache=disable_cache,
            cache_namespace=effective_cache_namespace,
        )

        # Rerank if enabled
        reranked_docs, rerank_info = await self._rerank_if_needed(
            rewritten_query,
            all_retrieved_docs,
            use_reranker=effective_use_reranker,
            reranker_type=reranker_type,
        )
        scored_docs = self._apply_result_scoring(
            reranked_docs,
            query_profile,
            use_final_score=use_final_score,
        )
        scored_docs = self._diversify_top_results(scored_docs, effective_top_k)

        # Post-process while preserving chunk metadata
        processed_docs = await document_processor.post_process_retrieval(scored_docs)

        # Build context string
        context_parts = [doc.page_content for doc in processed_docs]
        context = "\n\n".join(context_parts) if context_parts else ""

        # Extract sources for frontend display
        sources = self._extract_sources(processed_docs)
        self._log_retrieval_summary("processed", processed_docs)

        return RetrievalResult(
            original_query=query,
            rewritten_query=rewritten_query,
            context=context,
            documents=processed_docs,
            sources=sources,
            diagnostics={
                "query_profile": {
                    "intent": query_profile.intent,
                    "preferred_chunk_types": query_profile.preferred_chunk_types,
                    "filters": query_profile.filters,
                    "personal_only": query_profile.personal_only,
                },
                "metadata_expression": metadata_expression,
                "skip_metadata_filter": skip_metadata_filter,
                "fetch_k": candidate_top_k,
                "retrieval_traces": retrieval_traces,
                "reranker": rerank_info,
            },
        )

    # =========================================================================
    # Retrieval execution
    # =========================================================================

    async def _execute_retrieval(
        self,
        rewritten_query: str,
        top_k: int,
        fetch_k: int,
        use_intelligent_ranker: bool,
        metadata_expression: Optional[str],
        query_profile: RecipeQueryIntent,
        user_id: Optional[str] = None,
        source_names: Optional[List[str]] = None,
        retrieval_mode: Optional[str] = None,
        ranker_weights: Optional[List[float]] = None,
        disable_cache: bool = False,
        cache_namespace: Optional[str] = None,
    ) -> tuple[List[Document], List[Dict[str, object]]]:
        """Execute retrieval across all configured sources."""
        all_docs: List[Document] = []
        traces: List[Dict[str, object]] = []

        for source_name in source_names or list(self.retrieval_modules.keys()):
            module = self.retrieval_modules.get(source_name)
            if not module:
                continue
            docs, trace = await self._retrieve_from_source(
                source_name=source_name,
                retrieval_module=module,
                rewritten_query=rewritten_query,
                top_k=top_k,
                fetch_k=fetch_k,
                use_intelligent_ranker=use_intelligent_ranker,
                metadata_expression=metadata_expression,
                query_profile=query_profile,
                user_id=user_id,
                retrieval_mode=retrieval_mode,
                ranker_weights=ranker_weights,
                disable_cache=disable_cache,
                cache_namespace=cache_namespace,
            )
            all_docs.extend(docs)
            traces.append(trace)

            self._log_retrieval_summary(f"source={source_name}", docs)

        logger.info("aggregated retrieved docs=%d", len(all_docs))
        return all_docs, traces

    async def _retrieve_from_source(
        self,
        source_name: str,
        retrieval_module: RetrievalOptimizationModule,
        rewritten_query: str,
        top_k: int,
        fetch_k: int,
        use_intelligent_ranker: bool,
        metadata_expression: Optional[str],
        query_profile: RecipeQueryIntent,
        user_id: Optional[str] = None,
        retrieval_mode: Optional[str] = None,
        ranker_weights: Optional[List[float]] = None,
        disable_cache: bool = False,
        cache_namespace: Optional[str] = None,
    ) -> tuple[List[Document], Dict[str, object]]:
        """Retrieve documents from a single source with caching."""
        logger.info("retrieving source=%s", source_name)
        sparse_query = build_sparse_query(rewritten_query, query_intent=query_profile.intent)
        expr = self._build_filter_expr(metadata_expression, source_name, user_id)

        # Check cache
        if self.cache_manager and not disable_cache:
            cached_docs = await self.cache_manager.get(
                source_name,
                rewritten_query,
                user_id if source_name == "personal" else None,
                namespace=cache_namespace,
            )
            if cached_docs:
                logger.info(
                    "Using cached results for source '%s': %d documents",
                    source_name,
                    len(cached_docs),
                )
                for doc in cached_docs:
                    if "retrieval_score" not in doc.metadata:
                        doc.metadata["retrieval_score"] = 1.0
                    doc.metadata["data_source"] = source_name
                return cached_docs, {
                    "source_name": source_name,
                    "cache_hit": True,
                    "retrieval_mode": retrieval_mode or "default",
                    "query_intent": query_profile.intent,
                    "query_type": query_profile.intent,
                    "dense_query": rewritten_query,
                    "sparse_query": sparse_query,
                    "fetch_k": fetch_k,
                    "dense_weight": None,
                    "bm25_weight": None,
                    "expr": expr,
                    "result_count": len(cached_docs),
                }

        # Determine ranker configuration
        resolved_ranker_type = None
        resolved_ranker_weights = None
        ranker_reason = self._retrieval_mode_reason(retrieval_mode)
        if use_intelligent_ranker:
            (
                resolved_ranker_type,
                resolved_ranker_weights,
                ranker_reason,
            ) = retrieval_module.intelligent_ranker_selection(
                rewritten_query,
                query_intent=query_profile.intent,
            )
        resolved_ranker_type, resolved_ranker_weights = self._resolve_retrieval_mode(
            retrieval_mode=retrieval_mode,
            intelligent_ranker=use_intelligent_ranker,
            current_ranker_type=resolved_ranker_type,
            current_ranker_weights=resolved_ranker_weights,
            explicit_ranker_weights=ranker_weights,
        )

        # Execute search
        try:
            retrieved_docs, retrieved_scores = await self._collect_candidates(
                retrieval_module=retrieval_module,
                rewritten_query=rewritten_query,
                sparse_query=sparse_query,
                query_profile=query_profile,
                top_k=top_k,
                fetch_k=fetch_k,
                expr=expr,
                retrieval_mode=retrieval_mode,
                ranker_type=resolved_ranker_type,
                ranker_weights=resolved_ranker_weights,
                source_name=source_name,
                user_id=user_id,
            )
        except Exception as exc:
            logger.error(
                "Error during retrieval from source '%s': %s", source_name, exc
            )
            return [], {
                "source_name": source_name,
                "cache_hit": False,
                "retrieval_mode": retrieval_mode or "default",
                "query_intent": query_profile.intent,
                "query_type": query_profile.intent,
                "dense_query": rewritten_query,
                "sparse_query": sparse_query,
                "ranker_type": resolved_ranker_type,
                "ranker_weights": resolved_ranker_weights,
                "dense_weight": resolved_ranker_weights[0] if resolved_ranker_weights and len(resolved_ranker_weights) >= 2 else None,
                "bm25_weight": resolved_ranker_weights[1] if resolved_ranker_weights and len(resolved_ranker_weights) >= 2 else None,
                "reason": ranker_reason,
                "fetch_k": fetch_k,
                "expr": expr,
                "error": str(exc),
                "result_count": 0,
            }

        # Annotate documents with scores and source
        for doc, score in zip(retrieved_docs, retrieved_scores):
            existing_source = doc.metadata.get("data_source")
            if existing_source and existing_source != source_name:
                logger.warning(
                    "Data source mismatch (metadata=%s, expected=%s). Overriding.",
                    existing_source,
                    source_name,
                )
            doc.metadata["data_source"] = existing_source or source_name
            doc.metadata["retrieval_score"] = score
            doc.metadata["retrieval_mode"] = retrieval_mode or "default"
            doc.metadata["dense_query"] = rewritten_query
            doc.metadata["sparse_query"] = sparse_query
            doc.metadata["query_intent"] = query_profile.intent
            doc.metadata["ranker_type"] = resolved_ranker_type
            doc.metadata["ranker_weights"] = resolved_ranker_weights
            if resolved_ranker_weights and len(resolved_ranker_weights) >= 2:
                doc.metadata["dense_weight"] = resolved_ranker_weights[0]
                doc.metadata["bm25_weight"] = resolved_ranker_weights[1]

        # Deduplicate by chunk identity while preserving chunk-level evidence.
        unique_docs: Dict[Optional[str], Document] = {}
        for doc in retrieved_docs:
            chunk_key = (
                doc.metadata.get("chunk_id")
                or doc.id
                or f"{doc.metadata.get('parent_id')}::{doc.metadata.get('chunk_type')}"
            )
            if chunk_key not in unique_docs:
                unique_docs[chunk_key] = doc
            elif (
                doc.metadata["retrieval_score"]
                > unique_docs[chunk_key].metadata["retrieval_score"]
            ):
                unique_docs[chunk_key] = doc

        final_docs = sorted(
            unique_docs.values(),
            key=lambda d: d.metadata.get("retrieval_score", 0.0),
            reverse=True,
        )

        # Cache results
        if self.cache_manager and not disable_cache:
            await self.cache_manager.set(
                source_name,
                rewritten_query,
                final_docs,
                user_id if source_name == "personal" else None,
                namespace=cache_namespace,
            )

        dense_weight = None
        bm25_weight = None
        if resolved_ranker_weights and len(resolved_ranker_weights) >= 2:
            dense_weight = resolved_ranker_weights[0]
            bm25_weight = resolved_ranker_weights[1]

        return final_docs, {
            "source_name": source_name,
            "cache_hit": False,
            "retrieval_mode": retrieval_mode or "default",
            "query_intent": query_profile.intent,
            "query_type": query_profile.intent,
            "dense_query": rewritten_query,
            "sparse_query": sparse_query,
            "ranker_type": resolved_ranker_type,
            "ranker_weights": resolved_ranker_weights,
            "dense_weight": dense_weight,
            "bm25_weight": bm25_weight,
            "reason": ranker_reason,
            "fetch_k": fetch_k,
            "expr": expr,
            "result_count": len(final_docs),
        }

    async def _collect_candidates(
        self,
        *,
        retrieval_module: RetrievalOptimizationModule,
        rewritten_query: str,
        sparse_query: str,
        query_profile: RecipeQueryIntent,
        top_k: int,
        fetch_k: int,
        expr: Optional[str],
        retrieval_mode: Optional[str],
        ranker_type: Optional[str],
        ranker_weights: Optional[List[float]],
        source_name: str,
        user_id: Optional[str],
    ) -> tuple[list[Document], list[float]]:
        if retrieval_mode in {"dense_only", "bm25_only"}:
            return await retrieval_module.hybrid_search(
                rewritten_query,
                top_k=fetch_k,
                fetch_k=fetch_k,
                ranker_type=ranker_type,
                ranker_weights=ranker_weights,
                expr=expr,
                retrieval_mode=retrieval_mode,
                dense_query=rewritten_query,
                sparse_query=sparse_query,
            )

        dense_docs, dense_scores = await retrieval_module.hybrid_search(
            rewritten_query,
            top_k=fetch_k,
            fetch_k=fetch_k,
            ranker_type="weighted",
            ranker_weights=[1.0, 0.0],
            expr=expr,
            retrieval_mode="dense_only",
            dense_query=rewritten_query,
            sparse_query=sparse_query,
        )
        sparse_docs, sparse_scores = await retrieval_module.hybrid_search(
            rewritten_query,
            top_k=fetch_k,
            fetch_k=fetch_k,
            ranker_type="weighted",
            ranker_weights=[0.0, 1.0],
            expr=expr,
            retrieval_mode="bm25_only",
            dense_query=rewritten_query,
            sparse_query=sparse_query,
        )
        exact_docs = await self._exact_match_candidates(
            retrieval_module=retrieval_module,
            query=rewritten_query,
            query_profile=query_profile,
            fetch_k=min(max(12, top_k * 2), fetch_k),
            source_name=source_name,
            user_id=user_id,
        )
        combined: dict[str, tuple[Document, float]] = {}
        for route_name, docs, scores in (
            ("dense", dense_docs, dense_scores),
            ("bm25", sparse_docs, sparse_scores),
            ("exact", exact_docs, [0.55] * len(exact_docs)),
        ):
            for doc, score in zip(docs, scores):
                meta = doc.metadata or {}
                candidate_sources = set(meta.get("candidate_sources") or [])
                candidate_sources.add(f"from_{route_name}")
                meta["candidate_sources"] = sorted(candidate_sources)
                key = str(meta.get("chunk_id") or doc.id or meta.get("parent_id") or "")
                previous = combined.get(key)
                if previous is None or score > previous[1]:
                    meta["retrieval_score"] = max(float(meta.get("retrieval_score", 0.0) or 0.0), float(score))
                    doc.metadata = meta
                    combined[key] = (doc, float(score))
                else:
                    existing_doc = previous[0]
                    existing_sources = set((existing_doc.metadata or {}).get("candidate_sources") or [])
                    existing_sources.update(candidate_sources)
                    existing_doc.metadata["candidate_sources"] = sorted(existing_sources)

        ordered = sorted(
            combined.values(),
            key=lambda item: float((item[0].metadata or {}).get("retrieval_score", item[1]) or item[1]),
            reverse=True,
        )
        docs = [doc for doc, _ in ordered[:fetch_k]]
        scores = [float((doc.metadata or {}).get("retrieval_score", score) or score) for doc, score in ordered[:fetch_k]]
        return docs, scores

    async def _exact_match_candidates(
        self,
        *,
        retrieval_module: RetrievalOptimizationModule,
        query: str,
        query_profile: RecipeQueryIntent,
        fetch_k: int,
        source_name: str,
        user_id: Optional[str],
    ) -> list[Document]:
        if source_name != "recipes":
            return []
        query_aliases = set(expand_alias_variants(query))
        query_aliases.add(canonicalize_text(query))
        query_ingredients = extract_query_ingredients(query)
        all_docs = await document_repository.list_for_matching(user_id=user_id)
        matched_parent_ids: list[str] = []
        for doc in all_docs:
            dish_name = canonicalize_text(doc.dish_name)
            category = canonicalize_text(doc.category)
            ingredients = [
                canonicalize_text(item.get("name", ""))
                for item in ((doc.recipe_metadata or {}).get("ingredients") or [])
                if item.get("name")
            ]
            if dish_name and any(alias and alias == dish_name for alias in query_aliases):
                matched_parent_ids.append(str(doc.id))
                continue
            if category and category in query_aliases and query_profile.intent == "recipe_recommendation_general":
                matched_parent_ids.append(str(doc.id))
                continue
            if ingredient_overlap(query_ingredients, ingredients) >= 0.5 and query_profile.intent in {
                "recipe_recommendation_by_ingredient",
                "recipe_ingredients",
                "recipe_recommendation",
            }:
                matched_parent_ids.append(str(doc.id))
        if not matched_parent_ids:
            return []
        return await retrieval_module.fetch_documents_by_parent_ids(matched_parent_ids[:fetch_k], limit=fetch_k)

    def _select_sources(self, query_profile: RecipeQueryIntent, user_id: Optional[str]) -> List[str]:
        if query_profile.personal_only and user_id:
            return ["personal"]
        source_names = ["recipes"]
        if user_id and "personal" in self.retrieval_modules:
            source_names.append("personal")
        return source_names

    @staticmethod
    def _normalize_score(value: float, pool: List[float]) -> float:
        if not pool:
            return 0.0
        minimum = min(pool)
        maximum = max(pool)
        if maximum - minimum < 1e-9:
            return 1.0 if value > 0 else 0.0
        normalized = (value - minimum) / (maximum - minimum)
        return max(0.0, min(normalized, 1.0))

    def _business_boost(
        self,
        metadata: Dict,
        query_profile: RecipeQueryIntent,
        query_aliases: set[str],
        query_ingredients: List[str],
    ) -> float:
        boost = 0.0
        if metadata.get("source_scope") == "personal":
            boost += 0.03
        if metadata.get("chunk_type") in query_profile.preferred_chunk_types:
            boost += 0.04
        candidate_sources = set(metadata.get("candidate_sources") or [])
        if {"from_dense", "from_bm25"}.issubset(candidate_sources):
            boost += 0.05
        dish_name = canonicalize_text(metadata.get("dish_name", ""))
        if dish_name and dish_name in query_aliases:
            boost += 0.08
            metadata["exact_dish_name_match"] = True
        ingredient_text = str(metadata.get("ingredients_text") or "")
        candidate_ingredients = [item for item in ingredient_text.split("|") if item]
        coverage = ingredient_overlap(query_ingredients, candidate_ingredients)
        metadata["ingredient_coverage"] = round(coverage, 6)
        if coverage > 0:
            boost += min(0.05, coverage * 0.05)
            metadata["ingredient_match"] = True
        if "from_exact" in candidate_sources:
            boost += 0.05
        return max(0.0, min(boost, 0.2))

    def _apply_result_scoring(
        self,
        docs: List[Document],
        query_profile: RecipeQueryIntent,
        use_final_score: bool | None = None,
    ) -> List[Document]:
        retrieval_values = [float((doc.metadata or {}).get("retrieval_score", 0.0) or 0.0) for doc in docs]
        rerank_values = [
            float((doc.metadata or {}).get("rerank_score", 0.0) or 0.0)
            for doc in docs
            if (doc.metadata or {}).get("rerank_score") is not None
        ]
        if use_final_score is False:
            docs.sort(
                key=lambda item: (
                    item.metadata.get("rerank_score")
                    if item.metadata.get("rerank_score") is not None
                    else item.metadata.get("retrieval_score", 0.0)
                ),
                reverse=True,
            )
            return docs
        ranked: List[Document] = []
        original_order = {id(doc): index for index, doc in enumerate(docs)}
        query_aliases = set(expand_alias_variants(query_profile.filters.get("raw_query", "")))
        query_ingredients = query_profile.filters.get("query_ingredients", [])
        for doc in docs:
            meta = doc.metadata or {}
            retrieval_score = float(meta.get("retrieval_score", 0.0) or 0.0)
            normalized_retrieval = self._normalize_score(retrieval_score, retrieval_values)
            rerank_score = meta.get("rerank_score")
            normalized_rerank = (
                self._normalize_score(float(rerank_score), rerank_values)
                if rerank_score is not None
                else None
            )
            business_boost = self._business_boost(meta, query_profile, query_aliases, query_ingredients)
            if rerank_score is not None:
                final_score = 0.65 * (normalized_rerank or 0.0) + 0.25 * normalized_retrieval + 0.10 * business_boost
            else:
                final_score = 0.85 * normalized_retrieval + 0.15 * business_boost
            meta["normalized_retrieval_score"] = round(normalized_retrieval, 6)
            meta["normalized_rerank_score"] = round(normalized_rerank, 6) if normalized_rerank is not None else None
            meta["business_boost"] = round(business_boost, 6)
            meta["final_score"] = round(final_score, 6)
            doc.metadata = meta
            ranked.append(doc)
        ranked.sort(key=lambda item: item.metadata.get("final_score", 0.0), reverse=True)
        for index, doc in enumerate(ranked):
            doc.metadata["changed_rank"] = original_order.get(id(doc), index) != index
        return ranked

    def _diversify_top_results(self, docs: List[Document], top_k: int) -> List[Document]:
        selected: List[Document] = []
        seen_parents: set[str] = set()
        for doc in docs:
            parent_id = str((doc.metadata or {}).get("parent_id") or "")
            if parent_id and parent_id in seen_parents:
                continue
            if parent_id:
                seen_parents.add(parent_id)
            selected.append(doc)
            if len(selected) >= top_k:
                return selected
        for doc in docs:
            if doc in selected:
                continue
            selected.append(doc)
            if len(selected) >= top_k:
                break
        return selected[:top_k]

    @staticmethod
    def _build_filter_expr(
        metadata_expression: Optional[str], source_name: str, user_id: Optional[str]
    ) -> Optional[str]:
        """Build filter expression with user scoping for personal documents."""
        if source_name != "personal" or not user_id:
            return metadata_expression

        user_filter = f'user_id == "{user_id}"'
        if metadata_expression:
            return f"({metadata_expression}) and ({user_filter})"
        return user_filter

    # =========================================================================
    # Personal document management
    # =========================================================================

    async def add_personal_document(
        self,
        *,
        user_id: str,
        document_id: str,
        dish_name: str,
        category: str,
        difficulty: str,
        data_source: str,
        content: str,
    ) -> None:
        """Add a user-owned document into the personal Milvus collection."""
        if not user_id:
            raise ValueError("user_id is required for personal documents")

        if "personal" not in self.retrieval_modules:
            raise RuntimeError("Personal retriever not initialized")

        metadata = {
            "source": f"personal::{user_id}",
            "parent_id": document_id,
            "doc_id": document_id,
            "dish_name": dish_name,
            "category": category,
            "difficulty": difficulty,
            "is_dish_index": False,
            "data_source": "personal",
            "user_id": user_id,
            "source_type": data_source,
            "source_scope": "personal",
            "chunk_type": "full",
            "sparse_text": content,
            "ingredients_text": "",
            "tags_text": "",
            "allergens_text": "",
            "prep_time_minutes": 0,
            "cook_time_minutes": 0,
            "total_time_minutes": 0,
            "content_hash": "",
        }

        # Create chunks
        chunks = document_processor.create_chunks(document_id, content, metadata)

        if chunks:
            retrieval_module = self.retrieval_modules["personal"]
            await asyncio.to_thread(retrieval_module.vectorstore.add_documents, chunks)
            logger.info("Indexed %d personal chunks for user %s", len(chunks), user_id)

    async def index_recipe_document(self, recipe: RecipeParseResult) -> List[Document]:
        source_name = "personal" if recipe.source_scope == "personal" else "recipes"
        if source_name not in self.retrieval_modules:
            raise RuntimeError(f"{source_name} retriever not initialized")
        chunks = document_processor.create_recipe_chunks(recipe)
        if chunks:
            retrieval_module = self.retrieval_modules[source_name]
            await asyncio.to_thread(retrieval_module.vectorstore.add_documents, chunks)
        return chunks

    async def update_personal_document(
        self,
        *,
        user_id: str,
        document_id: str,
        dish_name: str,
        category: str,
        difficulty: str,
        data_source: str,
        content: str,
    ) -> None:
        """Update an existing personal document."""
        await self.delete_personal_document(user_id=user_id, document_id=document_id)
        await self.add_personal_document(
            user_id=user_id,
            document_id=document_id,
            dish_name=dish_name,
            category=category,
            difficulty=difficulty,
            data_source=data_source,
            content=content,
        )
        logger.info("Updated personal document id=%s user=%s", document_id, user_id)

    async def delete_personal_document(
        self,
        *,
        user_id: str,
        document_id: str,
    ) -> None:
        """Delete a personal document's chunks from the vector store."""
        if "personal" not in self.retrieval_modules:
            logger.warning("Personal retriever not initialized, skipping delete")
            return

        retrieval_module = self.retrieval_modules["personal"]
        expr = f'parent_id == "{document_id}" and user_id == "{user_id}"'

        try:
            await asyncio.to_thread(
                retrieval_module.vectorstore.col.delete,  # type: ignore
                expr,
            )
            logger.info(
                "Deleted personal document chunks id=%s user=%s", document_id, user_id
            )
        except Exception as e:
            logger.warning("Failed to delete personal document chunks: %s", e)

    async def delete_document_chunks(
        self,
        *,
        source_name: str,
        document_id: str,
        user_id: Optional[str] = None,
    ) -> None:
        if source_name not in self.retrieval_modules:
            logger.warning("%s retriever not initialized, skipping delete", source_name)
            return
        expr = f'parent_id == "{document_id}"'
        if user_id:
            expr = f'{expr} and user_id == "{user_id}"'
        try:
            await asyncio.to_thread(self.retrieval_modules[source_name].vectorstore.col.delete, expr)  # type: ignore
        except Exception as exc:
            logger.warning("Failed to delete chunks for %s/%s: %s", source_name, document_id, exc)

    # =========================================================================
    # Helper methods
    # =========================================================================

    async def _rerank_if_needed(
        self,
        rewritten_query: str,
        docs_for_rerank,
        use_reranker: bool | None = None,
        reranker_type: str | None = None,
    ) -> tuple[list[Document], dict[str, object]]:
        reranker_enabled = self.config.reranker.enabled if use_reranker is None else use_reranker
        reranker = self._get_reranker(reranker_type) if reranker_enabled else None
        if reranker and reranker_enabled:
            logger.info("reranking docs=%d", len(docs_for_rerank))
            reranker_diagnostics = reranker.diagnostics()
            reranked_docs = await reranker.rerank(rewritten_query, docs_for_rerank)
            return reranked_docs, {
                "enabled": True,
                "model": reranker_diagnostics.get("model") or self.config.reranker.model_name,
                "called": True,
                "available": reranker_diagnostics.get("available"),
                "preflight_error": reranker_diagnostics.get("preflight_error"),
                "provider": reranker_diagnostics.get("provider"),
                "base_url": reranker_diagnostics.get("base_url"),
                "api_key_present": reranker_diagnostics.get("api_key_present"),
                "api_key_prefix": reranker_diagnostics.get("api_key_prefix"),
                "input_count": len(docs_for_rerank),
                "output_count": len(reranked_docs),
                "reranked_count": sum(
                    1 for doc in reranked_docs if doc.metadata.get("rerank_score") is not None
                ),
                "error": next(
                    (
                        doc.metadata.get("rerank_error")
                        for doc in reranked_docs
                        if doc.metadata.get("rerank_error")
                    ),
                    reranker_diagnostics.get("preflight_error"),
                ),
            }
        return docs_for_rerank, {
            "enabled": bool(reranker_enabled),
            "model": self.config.reranker.model_name if reranker_enabled else None,
            "called": False,
            "available": False if reranker_enabled else None,
            "preflight_error": "reranker_not_initialized" if reranker_enabled else None,
            "provider": reranker_type or self.config.reranker.type if reranker_enabled else None,
            "base_url": self.config.reranker.base_url if reranker_enabled else None,
            "api_key_present": bool(self.config.reranker.api_key) if reranker_enabled else None,
            "api_key_prefix": (self.config.reranker.api_key or "")[:8] if reranker_enabled and self.config.reranker.api_key else None,
            "input_count": len(docs_for_rerank),
            "output_count": len(docs_for_rerank),
            "reranked_count": 0,
            "error": "reranker_not_initialized" if reranker_enabled else None,
        }

    def _create_reranker(self, reranker_type: str | None) -> BaseReranker | None:
        effective_type = reranker_type or self.config.reranker.type
        if effective_type in {"none", "", None}:  # type: ignore[comparison-overlap]
            return None
        if effective_type == "siliconflow":
            from app.rag.rerankers.siliconflow_reranker import SiliconFlowReranker

            return SiliconFlowReranker(self.config.reranker)
        if effective_type == "bailian":
            from app.rag.rerankers.bailian_reranker import BailianReranker

            return BailianReranker(self.config.reranker)
        if effective_type == "local":
            from app.rag.rerankers.local_reranker import LocalReranker

            return LocalReranker(self.config.reranker)
        logger.warning("Unknown reranker type '%s'", effective_type)
        return None

    def _get_reranker(self, reranker_type: str | None) -> BaseReranker | None:
        effective_type = reranker_type or self.config.reranker.type
        if effective_type not in self._reranker_cache:
            self._reranker_cache[effective_type] = self._create_reranker(effective_type)
        return self._reranker_cache.get(effective_type)

    def _resolve_retrieval_mode(
        self,
        *,
        retrieval_mode: Optional[str],
        intelligent_ranker: bool,
        current_ranker_type: Optional[str],
        current_ranker_weights: Optional[List[float]],
        explicit_ranker_weights: Optional[List[float]],
    ) -> tuple[Optional[str], Optional[List[float]]]:
        if explicit_ranker_weights is not None:
            return "weighted", explicit_ranker_weights

        if retrieval_mode == "dense_only":
            return "weighted", [1.0, 0.0]
        if retrieval_mode == "bm25_only":
            return "weighted", [0.0, 1.0]
        if retrieval_mode == "hybrid_fixed":
            return "weighted", [0.5, 0.5]
        if retrieval_mode in {"hybrid_intelligent", "hybrid_intelligent_rerank"} and intelligent_ranker:
            return current_ranker_type, current_ranker_weights
        return current_ranker_type, current_ranker_weights

    def _build_cache_namespace(
        self,
        *,
        top_k: int,
        fetch_k: int,
        skip_rewrite: bool,
        retrieval_mode: Optional[str],
        use_intelligent_ranker: bool,
        use_reranker: bool,
        reranker_type: str | None,
        use_final_score: bool,
        ranker_weights: Optional[List[float]],
        cache_namespace: Optional[str],
    ) -> str:
        payload = {
            "namespace": cache_namespace or "default",
            "top_k": top_k,
            "fetch_k": fetch_k,
            "skip_rewrite": skip_rewrite,
            "retrieval_mode": retrieval_mode or "default",
            "use_intelligent_ranker": use_intelligent_ranker,
            "use_reranker": use_reranker,
            "reranker_type": reranker_type or self.config.reranker.type,
            "use_final_score": use_final_score,
            "ranker_weights": ranker_weights,
        }
        payload_text = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        return f"cfg:{hashlib.sha1(payload_text.encode('utf-8')).hexdigest()[:16]}"

    @staticmethod
    def _retrieval_mode_reason(retrieval_mode: Optional[str]) -> str:
        if retrieval_mode == "dense_only":
            return "dense_only: dense vector retrieval only"
        if retrieval_mode == "bm25_only":
            return "bm25_only: sparse BM25 retrieval only"
        if retrieval_mode == "hybrid_fixed":
            return "hybrid_fixed: fixed dense/sparse weighting"
        if retrieval_mode == "hybrid_intelligent":
            return "hybrid_intelligent: query-intent weighted hybrid retrieval"
        if retrieval_mode == "hybrid_intelligent_rerank":
            return "hybrid_intelligent_rerank: query-intent hybrid retrieval with rerank"
        return "default retrieval configuration"

    def _log_retrieval_summary(self, stage: str, docs: List[Document]) -> None:
        """Log a summary of retrieved documents."""
        summaries = []
        for doc in docs:
            meta = doc.metadata or {}
            summaries.append(
                {
                    "rerank_score": meta.get("rerank_score"),
                    "dish_name": meta.get("dish_name"),
                    "difficulty": meta.get("difficulty"),
                    "category": meta.get("category"),
                    "parent_id": meta.get("parent_id"),
                    "retrieval_score": meta.get("retrieval_score"),
                }
            )
        logger.info("retrieval %s docs=%d", stage, len(docs))
        for summary in summaries:
            logger.info("  %s", summary)

    def _extract_sources(self, documents: List[Document]) -> List[Dict]:
        """
        Extract source information from documents for frontend display.

        Returns unified format: {"type": "rag", "info": str, "url": optional str}
        The 'info' field combines dish_name/title for display.
        """
        sources = []
        seen = set()

        for doc in documents:
            metadata = doc.metadata or {}
            # Build info from title or category
            title = (
                metadata.get("dish_name")
                or metadata.get("title")
                or metadata.get("source_title")
            )
            info = title or metadata.get("category") or "CookHero 知识库"

            # Build unified source dict
            source_info: Dict[str, object] = {
                "type": "rag",
                "info": info,
                "doc_id": metadata.get("doc_id") or metadata.get("parent_id"),
                "parent_id": metadata.get("parent_id"),
                "chunk_id": metadata.get("chunk_id") or doc.id,
                "dish_name": metadata.get("dish_name"),
                "source_scope": metadata.get("source_scope"),
                "source_type": metadata.get("source_type"),
                "source": metadata.get("source"),
                "chunk_type": metadata.get("chunk_type"),
                "retrieval_score": metadata.get("retrieval_score"),
                "normalized_retrieval_score": metadata.get("normalized_retrieval_score"),
                "rerank_score": metadata.get("rerank_score"),
                "normalized_rerank_score": metadata.get("normalized_rerank_score"),
                "business_boost": metadata.get("business_boost"),
                "final_score": metadata.get("final_score"),
                "changed_rank": metadata.get("changed_rank"),
                "ranker_type": metadata.get("ranker_type"),
                "ranker_weights": metadata.get("ranker_weights"),
                "candidate_sources": metadata.get("candidate_sources") or [],
                "matched_text_preview": metadata.get("matched_text_preview") or doc.page_content[:240],
                "metadata": metadata,
            }
            if metadata.get("url"):
                source_info["url"] = str(metadata["url"])

            key = (
                source_info["doc_id"],
                source_info["chunk_id"],
            )
            if key not in seen:
                seen.add(key)
                sources.append(source_info)

        return sources


class _LazyRAGServiceProxy:
    """Lazy proxy so importing modules does not require full RAG dependencies."""

    def __init__(self):
        self._instance: RAGService | None = None

    def _get_instance(self) -> RAGService:
        if self._instance is None:
            self._instance = RAGService()
        return self._instance

    def __getattr__(self, item):
        return getattr(self._get_instance(), item)


# Instantiate the singleton proxy
rag_service_instance = _LazyRAGServiceProxy()
