# app/rag/pipeline/retrieval.py
import asyncio
import logging
from typing import Any, List, Optional, Tuple

from langchain_core.documents import Document

from app.rag.pipeline.sparse_utils import build_sparse_query

logger = logging.getLogger(__name__)

try:
    from langchain_milvus import Milvus
    from pymilvus import AnnSearchRequest
except ImportError:  # pragma: no cover - optional dependency handling
    Milvus = Any  # type: ignore[misc,assignment]
    AnnSearchRequest = Any  # type: ignore[misc,assignment]


class RetrievalOptimizationModule:
    """
    Handles dense, sparse, and hybrid retrieval against Milvus.
    """

    def __init__(
        self,
        vectorstore: Milvus,
        score_threshold: float = 0.0,
        default_ranker_type: str = "rrf",
        default_ranker_weights: List[float] = [0.5, 0.5],
    ):
        if not vectorstore:
            raise ValueError("Vectorstore must be provided.")

        self.vectorstore = vectorstore
        self.score_threshold = score_threshold
        self.default_ranker_type = default_ranker_type
        self.default_ranker_weights = default_ranker_weights

        self.vector_fields = self._as_list(getattr(vectorstore, "_vector_field", []))
        self.embedding_field_list = self._as_list(
            getattr(vectorstore, "_vector_fields_from_embedding", [])
        )
        self.embedding_fields = set(self.embedding_field_list)
        self.search_params = self._as_list(getattr(vectorstore, "search_params", []))
        self.dense_field = next(
            (field for field in self.vector_fields if field in self.embedding_fields),
            None,
        )
        self.sparse_field = next(
            (field for field in self.vector_fields if field not in self.embedding_fields),
            None,
        )

        logger.info(
            "Retrieval module initialized dense_field=%s sparse_field=%s",
            self.dense_field,
            self.sparse_field,
        )

    async def hybrid_search(
        self,
        query: str,
        top_k: int,
        ranker_type: Optional[str] = None,
        ranker_weights: Optional[List[float]] = None,
        score_threshold: Optional[float] = None,
        expr: Optional[str] = None,
        retrieval_mode: Optional[str] = None,
        fetch_k: Optional[int] = None,
        dense_query: Optional[str] = None,
        sparse_query: Optional[str] = None,
    ) -> Tuple[List[Document], List[float]]:
        ranker_type = ranker_type or self.default_ranker_type
        ranker_weights = ranker_weights or self.default_ranker_weights
        score_threshold = score_threshold if score_threshold is not None else self.score_threshold
        fetch_k = fetch_k or int(top_k * 8)
        dense_query = dense_query or query
        sparse_query = sparse_query or query

        logger.info(
            "retrieval mode=%s top_k=%d fetch_k=%d ranker=%s weights=%s",
            retrieval_mode or "default",
            top_k,
            fetch_k,
            ranker_type,
            ranker_weights,
        )

        if retrieval_mode == "dense_only":
            results = await asyncio.to_thread(
                self._single_field_search,
                self.dense_field,
                dense_query,
                top_k,
                expr,
                fetch_k,
            )
        elif retrieval_mode == "bm25_only":
            results = await asyncio.to_thread(
                self._single_field_search,
                self.sparse_field,
                sparse_query,
                top_k,
                expr,
                fetch_k,
            )
        else:
            results = await asyncio.to_thread(
                self._hybrid_field_search,
                dense_query,
                sparse_query,
                top_k,
                fetch_k,
                expr,
                ranker_type,
                ranker_weights,
            )

        docs, scores = [], []
        for doc, score in results:
            docs.append(doc)
            scores.append(score)

        logger.info("retrieval returned docs=%d", len(docs))

        if score_threshold > 0 and ranker_type == "weighted":
            filtered = [
                (doc, score)
                for doc, score in zip(docs, scores)
                if score >= score_threshold
            ]
            return [doc for doc, _ in filtered], [score for _, score in filtered]

        return docs, scores

    async def fetch_documents_by_parent_ids(self, parent_ids: list[str], *, limit: int) -> list[Document]:
        if not parent_ids:
            return []
        return await asyncio.to_thread(self._fetch_documents_by_parent_ids, parent_ids, limit)

    def intelligent_ranker_selection(
        self, query: str, *, query_intent: str | None = None
    ) -> Tuple[str, List[float], str]:
        intent = query_intent or "unknown"
        query_lower = query.lower()
        token_count = len(build_sparse_query(query, query_intent=query_intent).split())
        exact_multi_keyword = token_count >= 6 or sum(1 for marker in ("和", "、", "，", ",") if marker in query) >= 1

        if exact_multi_keyword and intent not in {"recipe_recommendation_general", "general"}:
            return "weighted", [0.3, 0.7], "multi-keyword query: strong sparse weighting"
        if intent == "recipe_steps":
            return "weighted", [0.7, 0.3], "recipe_steps: explicit dish/how-to query favors dense semantics"
        if intent == "recipe_ingredients":
            return "weighted", [0.5, 0.5], "recipe_ingredients: blend dense semantics with lexical ingredient match"
        if intent == "recipe_tips":
            return "weighted", [0.6, 0.4], "recipe_tips: favor dense semantics with some lexical cues"
        if intent in {"recipe_recommendation_by_ingredient", "recipe_recommendation"}:
            return "weighted", [0.35, 0.65], f"{intent}: ingredient reverse lookup favors sparse matching"
        if intent == "recipe_recommendation_general":
            return "weighted", [0.9, 0.1], "recipe_recommendation_general: broad recommendation favors dense semantics"
        if intent in {"recipe_nutrition", "recipe_difficulty_or_time"}:
            return "weighted", [0.7, 0.3], f"{intent}: favor dense semantics with metadata cues"
        if intent in {"general"}:
            return "weighted", [0.7, 0.3], f"{intent}: favor semantic recommendation retrieval"

        keyword_indicators = ["怎么做", "如何", "步骤", "方法", "做法", "recipe", "how to"]
        if any(indicator in query_lower for indicator in keyword_indicators):
            return "weighted", [0.3, 0.7], "keyword-heavy query: prefer sparse matching"

        semantic_indicators = [
            "推荐",
            "类似",
            "什么菜",
            "有哪些",
            "有什么",
            "适合",
            "建议",
            "recommend",
            "similar",
            "suggest",
        ]
        if any(indicator in query_lower for indicator in semantic_indicators):
            return "weighted", [0.7, 0.3], "semantic/fuzzy query: prefer dense matching"

        return "weighted", [0.7, 0.3], "default dense-leaning hybrid"

    def expand_sparse_query(self, query: str, *, query_intent: str | None = None) -> str:
        return build_sparse_query(query, query_intent=query_intent)

    def _single_field_search(
        self,
        field: Optional[str],
        query_text: str,
        top_k: int,
        expr: Optional[str],
        fetch_k: int,
    ) -> List[Tuple[Document, float]]:
        if not field:
            logger.warning("Single-field search skipped because field is missing.")
            return []

        field_index = self.vector_fields.index(field)
        search_param = self.search_params[field_index] if field_index < len(self.search_params) else None
        search_data: List[float] | dict[int, float] | str
        if field in self.embedding_fields:
            embedding_func = self._as_list(self.vectorstore.embedding_func)[
                self.embedding_field_list.index(field)
            ]
            search_data = embedding_func.embed_query(query_text)
        else:
            search_data = query_text

        output_fields = self._output_fields()
        results = self.vectorstore.client.search(
            self.vectorstore.collection_name,
            data=[search_data],
            anns_field=field,
            search_params=search_param,
            limit=fetch_k,
            filter=expr,
            output_fields=output_fields,
            timeout=getattr(self.vectorstore, "timeout", None),
        )
        parsed = self.vectorstore._parse_documents_from_search_results(results)  # type: ignore[attr-defined]
        return parsed[:top_k]

    def _hybrid_field_search(
        self,
        dense_query: str,
        sparse_query: str,
        top_k: int,
        fetch_k: int,
        expr: Optional[str],
        ranker_type: Optional[str],
        ranker_weights: Optional[List[float]],
    ) -> List[Tuple[Document, float]]:
        search_requests = []
        ranker = self.vectorstore._create_ranker(  # type: ignore[attr-defined]
            ranker_type=ranker_type,
            ranker_params={"weights": ranker_weights or self.default_ranker_weights, "norm_score": True},
        )
        for field_index, field in enumerate(self.vector_fields):
            param_dict = self.search_params[field_index] if field_index < len(self.search_params) else None
            if field in self.embedding_fields:
                embedding_index = self.embedding_field_list.index(field)
                embedding_func = self._as_list(self.vectorstore.embedding_func)[embedding_index]
                search_data = embedding_func.embed_query(dense_query)
            else:
                search_data = sparse_query
            search_requests.append(
                AnnSearchRequest(
                    data=[search_data],
                    anns_field=field,
                    param=param_dict,
                    limit=fetch_k,
                    expr=expr,
                )
            )

        output_fields = self._output_fields()
        results = self.vectorstore.client.hybrid_search(
            self.vectorstore.collection_name,
            reqs=search_requests,
            ranker=ranker,
            limit=top_k,
            output_fields=output_fields,
            timeout=getattr(self.vectorstore, "timeout", None),
        )
        return self.vectorstore._parse_documents_from_search_results(results)  # type: ignore[attr-defined]

    def _output_fields(self) -> list[str]:
        if getattr(self.vectorstore, "enable_dynamic_field", False):
            return ["*"]
        return self.vectorstore._remove_forbidden_fields(self.vectorstore.fields[:])  # type: ignore[attr-defined]

    def _fetch_documents_by_parent_ids(self, parent_ids: list[str], limit: int) -> list[Document]:
        quoted = ", ".join(f'"{item}"' for item in parent_ids if item)
        if not quoted:
            return []
        expr = f"parent_id in [{quoted}]"
        output_fields = self._output_fields()
        rows = self.vectorstore.col.query(expr=expr, output_fields=output_fields, limit=limit)  # type: ignore[attr-defined]
        documents: list[Document] = []
        for row in rows:
            metadata = dict(row)
            page_content = str(metadata.pop("text", "") or metadata.pop("page_content", "") or metadata.get("matched_text_preview", ""))
            doc_id = str(metadata.get("chunk_id") or metadata.get("id") or metadata.get("pk") or "")
            documents.append(Document(id=doc_id or None, page_content=page_content, metadata=metadata))
        return documents[:limit]

    @staticmethod
    def _as_list(value: Any) -> list[Any]:
        if value is None:
            return []
        return value if isinstance(value, list) else [value]
