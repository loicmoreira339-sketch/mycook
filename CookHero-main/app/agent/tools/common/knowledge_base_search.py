"""Knowledge-base retrieval tool for the Agent runtime."""

import logging

from app.agent.tools.base import BaseTool
from app.agent.types import ToolResult
from app.services.rag_service import rag_service_instance

logger = logging.getLogger(__name__)


class KnowledgeBaseSearchTool(BaseTool):
    """Search CookHero's local recipe and cooking knowledge base."""

    name = "knowledge_base_search"
    description = (
        "Search CookHero's built-in recipe and cooking knowledge base and "
        "return retrieval context plus cited sources."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query for CookHero recipes or cooking knowledge.",
            },
            "skip_rewrite": {
                "type": "boolean",
                "description": "Whether to skip lightweight retrieval query rewriting.",
                "default": False,
            },
        },
        "required": ["query"],
    }

    async def execute(
        self, query: str = "", skip_rewrite: bool = False, **kwargs
    ) -> ToolResult:
        if not query:
            return ToolResult(success=False, error="Query is required")

        try:
            retrieval_result = await rag_service_instance.retrieve(
                query=query,
                skip_rewrite=skip_rewrite,
                user_id=kwargs.get("user_id"),
                conversation_id=kwargs.get("conversation_id"),
            )

            return ToolResult(
                success=True,
                data={
                    "query": query,
                    "rewritten_query": retrieval_result.rewritten_query,
                    "context": retrieval_result.context,
                    "sources": retrieval_result.sources,
                    "document_count": len(retrieval_result.documents),
                },
            )
        except Exception as exc:
            logger.exception("Knowledge base search failed: %s", exc)
            return ToolResult(
                success=False,
                error=f"Knowledge base search failed: {exc}",
            )


__all__ = ["KnowledgeBaseSearchTool"]
