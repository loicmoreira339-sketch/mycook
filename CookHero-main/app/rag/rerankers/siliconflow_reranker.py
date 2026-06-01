# app/rag/rerankers/siliconflow_reranker.py
import logging
import httpx
from typing import List

from app.rag.rerankers.base import BaseReranker
from langchain_core.documents import Document
from app.config.rag_config import RerankerConfig

logger = logging.getLogger(__name__)

class SiliconFlowReranker(BaseReranker):
    """
    A reranker that uses the dedicated SiliconFlow rerank API endpoint.
    """

    def __init__(self, reranker_config: RerankerConfig):
        """
        Initializes the SiliconFlow Reranker.
        Args:
            reranker_config: The configuration for the reranker.
        """
        self.config = reranker_config
        self.api_url = self.config.base_url
        self.api_key = (self.config.api_key or "").strip()
        self.preflight_error = self._validate_configuration()
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    async def rerank(self, query: str, documents: List[Document]) -> List[Document]:
        """
        Reranks and filters documents using the SiliconFlow API.

        Args:
            query: The user's query.
            documents: The list of documents to rerank.

        Returns:
            A filtered and sorted list of documents deemed most relevant.
        """
        if not documents:
            return []

        if self.preflight_error:
            logger.warning("Skipping rerank due to preflight error: %s", self.preflight_error)
            for doc in documents:
                doc.metadata["rerank_error"] = self.preflight_error
                doc.metadata["rerank_score"] = None
            return documents

        logger.info(f"Reranking {len(documents)} documents with SiliconFlow API...")
        
        doc_contents = [doc.page_content for doc in documents]
        
        payload = {
            "model": self.config.model_name,
            "query": query,
            "documents": doc_contents,
        }

        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(self.api_url, headers=self.headers, json=payload, timeout=30.0)  # type: ignore
                response.raise_for_status()
                api_results = response.json()
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error occurred during rerank API call: {e}")
            logger.error(f"Response content: {e.response.text}")
            error_message = self._format_http_error(e)
            for doc in documents:
                doc.metadata["rerank_error"] = error_message
                doc.metadata["rerank_score"] = None
            # Fallback: return original documents on API error
            return documents
        except Exception as e:
            logger.error(f"An unexpected error occurred during rerank API call: {e}")
            for doc in documents:
                doc.metadata["rerank_error"] = str(e)
                doc.metadata["rerank_score"] = None
            # Fallback: return original documents
            return documents

        # Process results
        results = api_results.get("results", [])
        if not results:
            logger.warning("Rerank API returned no results.")
            for doc in documents:
                doc.metadata["rerank_error"] = "empty_rerank_results"
            return documents

        score_by_index = {
            res.get("index"): float(res.get("relevance_score", 0.0) or 0.0)
            for res in results
            if res.get("index") is not None
        }
        ranked_docs = []
        for res in results:
            score = float(res.get("relevance_score", 0.0) or 0.0)
            index = res.get("index")
            if index is None or index >= len(documents):
                continue

            logger.info(f"Document {documents[index].metadata.get('dish_name', 'unknown')} received rerank score: {score}")
            documents[index].metadata["rerank_score"] = score
            ranked_docs.append(documents[index])

        for idx, doc in enumerate(documents):
            if idx not in score_by_index:
                doc.metadata["rerank_score"] = None
                ranked_docs.append(doc)

        ranked_docs.sort(key=lambda doc: doc.metadata.get("rerank_score", 0.0), reverse=True)

        logger.info(f"Reranking complete. {len(documents)} -> {len(ranked_docs)} documents.")

        return ranked_docs

    def diagnostics(self) -> dict:
        masked_prefix = self.api_key[:8] if self.api_key else None
        return {
            "provider": "siliconflow",
            "model": self.config.model_name,
            "base_url": self.api_url,
            "api_key_present": bool(self.api_key),
            "api_key_prefix": masked_prefix,
            "available": self.preflight_error is None,
            "preflight_error": self.preflight_error,
        }

    def _validate_configuration(self) -> str | None:
        if not self.api_key:
            return "reranker_api_key_missing: set RERANKER_API_KEY or SILICONFLOW_API_KEY to a valid SiliconFlow platform key"

        lowered = self.api_key.lower()
        if any(marker in lowered for marker in ("your-", "placeholder", "here", "example")):
            return "reranker_api_key_placeholder: replace the placeholder with a real SiliconFlow platform key"

        if self.api_key == self.config.model_name:
            return "reranker_api_key_invalid: API key must be a SiliconFlow platform key, not the model name"

        if not self.api_key.startswith("sk-"):
            return "reranker_api_key_suspect: expected a SiliconFlow platform key (usually starts with 'sk-')"

        if not self.api_url:
            return "reranker_base_url_missing: configure reranker.base_url"

        return None

    def _format_http_error(self, error: httpx.HTTPStatusError) -> str:
        status_code = error.response.status_code
        if status_code == 401:
            return (
                "reranker_authentication_failed: SiliconFlow returned 401 Unauthorized. "
                "Check that RERANKER_API_KEY is a valid SiliconFlow platform key for the rerank endpoint."
            )
        return str(error)
