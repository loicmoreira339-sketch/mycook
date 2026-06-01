from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.rag.evaluation.reporting import write_json
from app.rag.vector_stores.vector_store_factory import inspect_collection_schema
from app.services.rag_service import RAGService

DEFAULT_QUERIES = [
    "西红柿炒鸡蛋怎么做？",
    "宫保鸡丁需要什么材料？",
    "有鸡蛋和番茄能做什么？",
    "推荐几道简单的家常菜",
]

MODE_CONFIGS: dict[str, dict[str, Any]] = {
    "dense_only": {
        "retrieval_mode": "dense_only",
        "use_intelligent_ranker": False,
        "use_reranker": False,
        "use_final_score": False,
        "ranker_weights": [1.0, 0.0],
    },
    "bm25_only": {
        "retrieval_mode": "bm25_only",
        "use_intelligent_ranker": False,
        "use_reranker": False,
        "use_final_score": False,
        "ranker_weights": [0.0, 1.0],
    },
    "hybrid_fixed": {
        "retrieval_mode": "hybrid_fixed",
        "use_intelligent_ranker": False,
        "use_reranker": False,
        "use_final_score": False,
        "ranker_weights": [0.5, 0.5],
    },
    "hybrid_intelligent": {
        "retrieval_mode": "hybrid_intelligent",
        "use_intelligent_ranker": True,
        "use_reranker": False,
        "use_final_score": False,
        "ranker_weights": None,
    },
    "hybrid_intelligent_rerank": {
        "retrieval_mode": "hybrid_intelligent_rerank",
        "use_intelligent_ranker": True,
        "use_reranker": True,
        "use_final_score": True,
        "ranker_weights": None,
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Debug dense/BM25/hybrid retrieval behavior.")
    parser.add_argument("--queries", nargs="*", help="Queries to debug.")
    parser.add_argument("--query-file", help="Optional file with one query per line.")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--collection", default=settings.rag.vector_store.collection_names["recipes"])
    parser.add_argument(
        "--skip-rewrite",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip query rewrite while debugging retrieval.",
    )
    parser.add_argument(
        "--disable-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable caches while debugging retrieval.",
    )
    parser.add_argument("--schema-only", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()

    output_path = Path(args.output) if args.output else (
        Path("reports") / f"debug_retrieval_modes_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
    )
    queries = _load_queries(args.queries, args.query_file)
    collection_debug = inspect_collection_schema(settings.database.milvus, args.collection)

    payload: dict[str, Any] = {
        "collection_debug": collection_debug,
        "queries": queries,
        "results": [],
    }
    if not args.schema_only:
        payload["results"] = asyncio.run(
            debug_retrieval_modes(
                queries=queries,
                top_k=args.top_k,
                skip_rewrite=args.skip_rewrite,
                disable_cache=args.disable_cache,
            )
        )

    write_json(output_path, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(output_path)


async def debug_retrieval_modes(
    *,
    queries: list[str],
    top_k: int,
    skip_rewrite: bool,
    disable_cache: bool,
) -> list[dict[str, Any]]:
    service = RAGService()
    rows: list[dict[str, Any]] = []

    for query in queries:
        for mode_name, overrides in MODE_CONFIGS.items():
            result = await service.retrieve(
                query=query,
                top_k=top_k,
                skip_rewrite=skip_rewrite,
                disable_cache=disable_cache,
                cache_namespace=f"debug:{mode_name}",
                retrieval_mode=overrides["retrieval_mode"],
                use_intelligent_ranker=overrides["use_intelligent_ranker"],
                use_reranker=overrides["use_reranker"],
                use_final_score=overrides["use_final_score"],
                ranker_weights=overrides["ranker_weights"],
            )
            top_sources = []
            for rank, source in enumerate(result.sources[:top_k], start=1):
                metadata = source.get("metadata") or {}
                top_sources.append(
                    {
                        "rank": rank,
                        "doc_id": source.get("doc_id") or metadata.get("doc_id"),
                        "parent_id": source.get("parent_id") or metadata.get("parent_id"),
                        "dish_name": source.get("dish_name") or metadata.get("dish_name"),
                        "chunk_type": source.get("chunk_type") or metadata.get("chunk_type"),
                        "source_scope": source.get("source_scope") or metadata.get("source_scope"),
                        "retrieval_score": source.get("retrieval_score")
                        if source.get("retrieval_score") is not None
                        else metadata.get("retrieval_score"),
                        "rerank_score": source.get("rerank_score")
                        if source.get("rerank_score") is not None
                        else metadata.get("rerank_score"),
                        "final_score": source.get("final_score")
                        if source.get("final_score") is not None
                        else metadata.get("final_score"),
                        "source_fields": {key: source.get(key) for key in sorted(source.keys()) if key != "metadata"},
                        "metadata": metadata,
                        "text_preview": (source.get("matched_text_preview") or "")[:240],
                    }
                )
            rows.append(
                {
                    "query": query,
                    "mode": mode_name,
                    "result_signature": _result_signature(top_sources),
                    "retrieval_diagnostics": result.diagnostics,
                    "top_sources": top_sources,
                }
            )
    return rows


def _load_queries(queries: list[str] | None, query_file: str | None) -> list[str]:
    values = [item.strip() for item in (queries or []) if item and item.strip()]
    if query_file:
        values.extend(
            line.strip()
            for line in Path(query_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    return values or list(DEFAULT_QUERIES)


def _result_signature(top_sources: list[dict[str, Any]]) -> str:
    payload = "||".join(
        "|".join(str(source.get(key) or "") for key in ("doc_id", "parent_id", "dish_name", "chunk_type"))
        for source in top_sources[:10]
    )
    return payload


if __name__ == "__main__":
    main()
