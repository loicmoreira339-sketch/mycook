from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.evaluation.offline_evaluator import OfflineRAGEvaluator, RetrievalConfigOverride

logging.basicConfig(level=logging.INFO)


CONFIG_PRESETS = {
    "dense_only": RetrievalConfigOverride(
        config_name="dense_only",
        retrieval_mode="dense_only",
        use_reranker=False,
        use_final_score=False,
        use_intelligent_ranker=False,
        ranker_weights=[1.0, 0.0],
    ),
    "bm25_only": RetrievalConfigOverride(
        config_name="bm25_only",
        retrieval_mode="bm25_only",
        use_reranker=False,
        use_final_score=False,
        use_intelligent_ranker=False,
        ranker_weights=[0.0, 1.0],
    ),
    "hybrid_fixed": RetrievalConfigOverride(
        config_name="hybrid_fixed",
        retrieval_mode="hybrid_fixed",
        use_reranker=False,
        use_final_score=False,
        use_intelligent_ranker=False,
        ranker_weights=[0.5, 0.5],
    ),
    "hybrid_intelligent": RetrievalConfigOverride(
        config_name="hybrid_intelligent",
        retrieval_mode="hybrid_intelligent",
        use_reranker=False,
        use_final_score=False,
        use_intelligent_ranker=True,
    ),
    "hybrid_intelligent_rerank": RetrievalConfigOverride(
        config_name="hybrid_intelligent_rerank",
        retrieval_mode="hybrid_intelligent_rerank",
        use_reranker=True,
        use_final_score=True,
        use_intelligent_ranker=True,
    ),
    "hybrid_intelligent_local_rerank": RetrievalConfigOverride(
        config_name="hybrid_intelligent_local_rerank",
        retrieval_mode="hybrid_intelligent_rerank",
        use_reranker=True,
        use_final_score=True,
        use_intelligent_ranker=True,
        reranker_type="local",
    ),
}


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run real retrieval-level RAG evaluation.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--config-name", default="hybrid_intelligent_rerank", choices=sorted(CONFIG_PRESETS.keys()))
    parser.add_argument("--top-k", type=int, default=9)
    parser.add_argument("--fetch-k", type=int, default=None)
    parser.add_argument(
        "--skip-rewrite",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip LLM query rewrite during retrieval evaluation.",
    )
    parser.add_argument(
        "--disable-cache",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Disable retrieval caches during evaluation.",
    )
    parser.add_argument(
        "--skip-metadata-filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip LLM metadata filter generation during retrieval evaluation.",
    )
    parser.add_argument("--enable-ragas", action="store_true")
    parser.add_argument("--ragas-limit", type=int, default=10)
    parser.add_argument("--reranker-type", choices=["none", "bailian", "siliconflow", "local"], default=None)
    args = parser.parse_args()

    evaluator = OfflineRAGEvaluator()
    config = CONFIG_PRESETS[args.config_name]
    config.top_k = args.top_k
    config.fetch_k = args.fetch_k
    config.skip_rewrite = args.skip_rewrite
    config.skip_metadata_filter = args.skip_metadata_filter
    config.disable_cache = args.disable_cache
    config.cache_namespace = args.config_name
    config.reranker_type = args.reranker_type or config.reranker_type
    summary = await evaluator.evaluate(
        args.dataset,
        output_dir=args.output_dir,
        config=config,
        top_k=args.top_k,
        fetch_k=args.fetch_k,
        skip_rewrite=args.skip_rewrite,
        skip_metadata_filter=args.skip_metadata_filter,
        disable_cache=args.disable_cache,
        cache_namespace=args.config_name,
        enable_ragas=args.enable_ragas,
        ragas_limit=args.ragas_limit,
    )
    print(json.dumps(summary["metrics"], ensure_ascii=False, indent=2))
    print(summary["summary_path"])


if __name__ == "__main__":
    asyncio.run(main())
