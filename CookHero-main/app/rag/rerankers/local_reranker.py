from __future__ import annotations

import asyncio
import logging
from typing import List

from langchain_core.documents import Document

from app.config.rag_config import RerankerConfig
from app.rag.rerankers.base import BaseReranker

logger = logging.getLogger(__name__)

try:
    from sentence_transformers import CrossEncoder
except ImportError:  # pragma: no cover
    CrossEncoder = None  # type: ignore[assignment]


class LocalReranker(BaseReranker):
    def __init__(self, reranker_config: RerankerConfig):
        self.config = reranker_config
        self.model_name = self.config.local_model_name
        self.preflight_error = self._validate_configuration()
        self._model = None

    async def rerank(self, query: str, documents: List[Document]) -> List[Document]:
        if not documents:
            return []
        if self.preflight_error:
            for doc in documents:
                doc.metadata["rerank_error"] = self.preflight_error
                doc.metadata["rerank_score"] = None
            return documents

        try:
            model = await asyncio.to_thread(self._get_model)
            pairs = [[query, doc.page_content] for doc in documents]
            scores = await asyncio.to_thread(model.predict, pairs)
        except Exception as exc:
            error_message = f"local_reranker_error: {exc}"
            logger.error("Local reranker failed: %s", exc)
            for doc in documents:
                doc.metadata["rerank_error"] = error_message
                doc.metadata["rerank_score"] = None
            return documents

        ranked = list(zip(documents, [float(score) for score in scores]))
        for doc, score in ranked:
            doc.metadata["rerank_score"] = score
        ranked.sort(key=lambda item: item[1], reverse=True)
        return [doc for doc, _ in ranked]

    def diagnostics(self) -> dict:
        return {
            "provider": "local",
            "model": self.model_name,
            "base_url": None,
            "api_key_present": None,
            "api_key_prefix": None,
            "available": self.preflight_error is None,
            "preflight_error": self.preflight_error,
        }

    def _get_model(self):
        if self._model is None:
            self._model = CrossEncoder(self.model_name, trust_remote_code=True)
        return self._model

    def _validate_configuration(self) -> str | None:
        if CrossEncoder is None:
            return "local_reranker_dependency_missing: install sentence-transformers to use local reranking"
        if not self.model_name:
            return "local_reranker_model_missing: configure reranker.local_model_name"
        return None
