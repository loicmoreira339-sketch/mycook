from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.evaluation.offline_evaluator import OfflineRAGEvaluator
from app.rag.evaluation.reporting import iso_now, utc_timestamp_slug, write_json, write_jsonl
from scripts.evaluate_rag import CONFIG_PRESETS


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run real ablation evaluation across RAG retrieval strategies.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", default="reports")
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
        default=True,
        help="Disable retrieval caches during ablation evaluation.",
    )
    parser.add_argument(
        "--skip-metadata-filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip LLM metadata filter generation during ablation evaluation.",
    )
    parser.add_argument("--configs", default="dense_only,bm25_only,hybrid_fixed,hybrid_intelligent,hybrid_intelligent_rerank")
    parser.add_argument("--reranker-type", choices=["none", "bailian", "siliconflow", "local"], default=None)
    args = parser.parse_args()

    evaluator = OfflineRAGEvaluator()
    started_at = iso_now()
    started = time.perf_counter()
    summaries = []
    details_rows = []
    config_names = [item.strip() for item in args.configs.split(",") if item.strip()]
    for name in config_names:
        if name not in CONFIG_PRESETS:
            raise ValueError(f"Unknown ablation config: {name}")
        preset = CONFIG_PRESETS[name]
        preset.top_k = args.top_k
        preset.fetch_k = args.fetch_k
        preset.skip_rewrite = args.skip_rewrite
        preset.skip_metadata_filter = args.skip_metadata_filter
        preset.disable_cache = args.disable_cache
        preset.cache_namespace = name
        if args.reranker_type:
            preset.reranker_type = args.reranker_type
        summary = await evaluator.evaluate(
            args.dataset,
            output_dir=args.output_dir,
            config=preset,
            top_k=args.top_k,
            fetch_k=args.fetch_k,
            skip_rewrite=args.skip_rewrite,
            skip_metadata_filter=args.skip_metadata_filter,
            disable_cache=args.disable_cache,
            cache_namespace=name,
            enable_ragas=False,
        )
        summaries.append(summary)
        details_path = Path(summary["details_path"])
        for line in details_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                row["config_name"] = name
                row["top_sources"] = _top_sources(row, args.top_k)
                details_rows.append(row)

    metrics_by_name = {item["config_name"]: item["metrics"] for item in summaries}
    diagnostics_by_name = {
        name: _config_diagnostics([row for row in details_rows if row.get("config_name") == name])
        for name in config_names
    }
    valid_summaries = [
        item
        for item in summaries
        if any(item["metrics"].get(key) is not None for key in ("recall_at_5", "mrr", "ndcg_at_5"))
        and not (item.get("rerank_diagnostics", {}).get("error_count") or 0)
    ]
    best_with_failures = [
        item for item in summaries if any(item["metrics"].get(key) is not None for key in ("recall_at_5", "mrr", "ndcg_at_5"))
    ]
    best = max(
        valid_summaries,
        key=lambda item: (
            item["metrics"].get("recall_at_5") or 0.0,
            item["metrics"].get("mrr") or 0.0,
            item["metrics"].get("ndcg_at_5") or 0.0,
        ),
    ) if valid_summaries else None
    best_including_failed_rerank = max(
        best_with_failures,
        key=lambda item: (
            item["metrics"].get("recall_at_5") or 0.0,
            item["metrics"].get("mrr") or 0.0,
            item["metrics"].get("ndcg_at_5") or 0.0,
        ),
    ) if best_with_failures else None
    improvements = {}
    for baseline in ("dense_only", "bm25_only"):
        if baseline in metrics_by_name and "hybrid_intelligent_rerank" in metrics_by_name:
            base = metrics_by_name[baseline]
            target = metrics_by_name["hybrid_intelligent_rerank"]
            improvements[f"hybrid_intelligent_rerank_vs_{baseline}"] = {
                "recall_at_5_delta": (target.get("recall_at_5") or 0.0) - (base.get("recall_at_5") or 0.0),
                "mrr_delta": (target.get("mrr") or 0.0) - (base.get("mrr") or 0.0),
                "ndcg_at_5_delta": (target.get("ndcg_at_5") or 0.0) - (base.get("ndcg_at_5") or 0.0),
                "recall_at_5_relative_percent": _relative(target.get("recall_at_5"), base.get("recall_at_5")),
                "mrr_relative_percent": _relative(target.get("mrr"), base.get("mrr")),
                "ndcg_at_5_relative_percent": _relative(target.get("ndcg_at_5"), base.get("ndcg_at_5")),
            }

    timestamp = utc_timestamp_slug()
    output_root = Path(args.output_dir)
    summary_path = output_root / f"rag_ablation_summary_{timestamp}.json"
    details_path = output_root / f"rag_ablation_details_{timestamp}.jsonl"
    payload = {
        "dataset_path": args.dataset,
        "dataset_size": summaries[0]["dataset_size"] if summaries else 0,
        "started_at": started_at,
        "finished_at": iso_now(),
        "duration_seconds": round(time.perf_counter() - started, 3),
        "configs": [
            {
                "config_name": item["config_name"],
                "retrieval_config": item["retrieval_config"],
                "metrics": item["metrics"],
                "metrics_by_task_type": item.get("metrics_by_task_type", {}),
                "rerank_diagnostics": item.get("rerank_diagnostics", {}),
                "errors": item["errors"],
                "unique_top1_count": diagnostics_by_name[item["config_name"]]["unique_top1_count"],
                "result_signature": diagnostics_by_name[item["config_name"]]["result_signature"],
            }
            for item in summaries
        ],
        "best_config": best["config_name"] if best else None,
        "best_config_including_failed_rerank": best_including_failed_rerank["config_name"] if best_including_failed_rerank else None,
        "improvements": improvements,
        "details_path": str(details_path),
    }
    write_json(summary_path, payload)
    write_jsonl(details_path, details_rows)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(summary_path)


def _relative(target: float | None, baseline: float | None) -> float | None:
    if target is None or baseline in (None, 0):
        return None
    return (target - baseline) / baseline * 100


def _top_sources(row: dict, limit: int) -> list[dict]:
    result = []
    for source in (row.get("retrieved_sources") or [])[:limit]:
        result.append(
            {
                "doc_id": source.get("doc_id"),
                "parent_id": source.get("parent_id"),
                "dish_name": source.get("dish_name"),
                "chunk_type": source.get("chunk_type"),
                "source_scope": source.get("source_scope"),
                "retrieval_score": source.get("retrieval_score"),
                "normalized_retrieval_score": source.get("normalized_retrieval_score"),
                "rerank_score": source.get("rerank_score"),
                "normalized_rerank_score": source.get("normalized_rerank_score"),
                "business_boost": source.get("business_boost"),
                "final_score": source.get("final_score"),
                "changed_rank": source.get("changed_rank"),
                "ranker_type": source.get("ranker_type"),
                "ranker_weights": source.get("ranker_weights"),
                "candidate_sources": source.get("candidate_sources"),
                "text_preview": source.get("text_preview"),
                "metadata": source.get("metadata"),
            }
        )
    return result


def _config_diagnostics(rows: list[dict]) -> dict[str, object]:
    top1_signatures = []
    topk_signatures = []
    for row in rows:
        top_sources = row.get("top_sources") or []
        top1 = top_sources[0] if top_sources else {}
        top1_signatures.append(
            "|".join(
                str(top1.get(key) or "")
                for key in ("doc_id", "parent_id", "dish_name", "chunk_type")
            )
        )
        topk_signatures.append(
            "||".join(
                "|".join(str(source.get(key) or "") for key in ("doc_id", "parent_id", "dish_name", "chunk_type"))
                for source in top_sources[:3]
            )
        )

    signature_payload = "\n".join(topk_signatures)
    return {
        "unique_top1_count": len({item for item in top1_signatures if item}),
        "result_signature": hashlib.sha1(signature_payload.encode("utf-8")).hexdigest(),
    }


if __name__ == "__main__":
    asyncio.run(main())
