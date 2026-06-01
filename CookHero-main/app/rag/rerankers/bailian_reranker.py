import logging
from typing import List

import httpx
from langchain_core.documents import Document

from app.config.rag_config import RerankerConfig
from app.rag.rerankers.base import BaseReranker

logger = logging.getLogger(__name__)


class BailianReranker(BaseReranker):
    """
    Reranker backed by Alibaba Cloud Bailian / DashScope text-rerank API.
    """

    def __init__(self, reranker_config: RerankerConfig):
        self.config = reranker_config
        self.api_url = (
            self.config.base_url
            or "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
        )
        self.api_key = (self.config.api_key or "").strip()
        self.preflight_error = self._validate_configuration()
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    async def rerank(self, query: str, documents: List[Document]) -> List[Document]:
        if not documents:
            return []

        if self.preflight_error:
            logger.warning("Skipping Bailian rerank due to preflight error: %s", self.preflight_error)
            for doc in documents:
                doc.metadata["rerank_error"] = self.preflight_error
                doc.metadata["rerank_score"] = None
            return documents

        payload = {
            "model": self.config.model_name,
            "input": {
                "query": query,
                "documents": [{"text": doc.page_content} for doc in documents],
            },
            "parameters": {
                "return_documents": False,
            },
        }

        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=30.0,
                )
                response.raise_for_status()
                api_results = response.json()
        except httpx.HTTPStatusError as error:
            logger.error("HTTP error occurred during Bailian rerank API call: %s", error)
            logger.error("Response content: %s", error.response.text)
            error_message = self._format_http_error(error)
            for doc in documents:
                doc.metadata["rerank_error"] = error_message
                doc.metadata["rerank_score"] = None
            return documents
        except Exception as error:
            logger.error("Unexpected Bailian rerank error: %s", error)
            for doc in documents:
                doc.metadata["rerank_error"] = str(error)
                doc.metadata["rerank_score"] = None
            return documents

        results = ((api_results or {}).get("output") or {}).get("results") or []
        if not results:
            logger.warning("Bailian rerank API returned no results.")
            for doc in documents:
                doc.metadata["rerank_error"] = "empty_rerank_results"
                doc.metadata["rerank_score"] = None
            return documents

        score_by_index = {
            item.get("index"): float(item.get("relevance_score", 0.0) or 0.0)
            for item in results
            if item.get("index") is not None
        }
        ranked_docs: List[Document] = []
        for item in results:
            index = item.get("index")
            if index is None or index >= len(documents):
                continue
            score = float(item.get("relevance_score", 0.0) or 0.0)
            documents[index].metadata["rerank_score"] = score
            ranked_docs.append(documents[index])

        for idx, doc in enumerate(documents):
            if idx not in score_by_index:
                doc.metadata["rerank_score"] = None
                ranked_docs.append(doc)

        ranked_docs.sort(key=lambda doc: doc.metadata.get("rerank_score", 0.0), reverse=True)
        return ranked_docs

    def diagnostics(self) -> dict:
        return {
            "provider": "bailian",
            "model": self.config.model_name,
            "base_url": self.api_url,
            "api_key_present": bool(self.api_key),
            "api_key_prefix": self.api_key[:8] if self.api_key else None,
            "available": self.preflight_error is None,
            "preflight_error": self.preflight_error,
        }

    def _validate_configuration(self) -> str | None:
        if not self.api_key:
            return "reranker_api_key_missing: set RERANKER_API_KEY, BAILIAN_API_KEY, or DASHSCOPE_API_KEY to a valid Bailian key"
        lowered = self.api_key.lower()
        if any(marker in lowered for marker in ("your-", "placeholder", "here", "example")):
            return "reranker_api_key_placeholder: replace the placeholder with a real Bailian key"
        if self.api_key == self.config.model_name:
            return "reranker_api_key_invalid: API key must be a Bailian key, not the model name"
        if not self.api_key.startswith("sk-"):
            return "reranker_api_key_suspect: expected a Bailian/DashScope API key (usually starts with 'sk-')"
        if not self.api_url:
            return "reranker_base_url_missing: configure reranker.base_url"
        return None

    def _format_http_error(self, error: httpx.HTTPStatusError) -> str:
        if error.response.status_code == 401:
            return (
                "reranker_authentication_failed: Bailian returned 401 Unauthorized. "
                "Check that RERANKER_API_KEY or BAILIAN_API_KEY is a valid DashScope/Bailian key."
            )
        return str(error)
