from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from app.config import settings
from app.rag.evaluation.dataset_loader import load_jsonl_dataset
from app.rag.evaluation.metrics import (
    aggregate_metrics,
    chunk_type_hit_rate,
    constraint_violation_rate,
    keyword_hit_rate,
    ndcg_at_k,
    percentile,
    personal_priority_at_1,
    precision_at_k,
    precision_upper_bound_estimate,
    recall_at_k,
    relevant_label_count,
    reciprocal_rank,
    success_at_k,
)
from app.rag.evaluation.reporting import iso_now, utc_timestamp_slug, write_json, write_jsonl
from app.rag.evaluation.schemas import RetrievalEvalDetail
from app.services.evaluation_service import evaluation_service
from app.services.rag_service import RetrievalResult, rag_service_instance

logger = logging.getLogger(__name__)

DEFAULT_RETRIEVAL_METRICS = {
    "recall_at_1": None,
    "recall_at_3": None,
    "recall_at_5": None,
    "precision_at_5": None,
    "success_at_5": None,
    "mrr": None,
    "ndcg_at_5": None,
    "chunk_type_hit_rate": None,
    "keyword_hit_rate": None,
    "personal_priority_at_1": None,
    "constraint_violation_rate": None,
    "avg_latency_ms": None,
    "p50_latency_ms": None,
    "p95_latency_ms": None,
    "avg_relevant_labels_per_query": None,
    "precision_at_5_upper_bound_estimate": None,
}


@dataclass
class RetrievalConfigOverride:
    config_name: str
    retrieval_mode: Optional[str] = None
    top_k: int = 9
    fetch_k: Optional[int] = None
    skip_rewrite: Optional[bool] = None
    skip_metadata_filter: Optional[bool] = None
    disable_cache: Optional[bool] = None
    cache_namespace: Optional[str] = None
    use_reranker: Optional[bool] = None
    reranker_type: Optional[str] = None
    use_final_score: Optional[bool] = None
    use_intelligent_ranker: Optional[bool] = None
    ranker_weights: Optional[list[float]] = None


class OfflineRAGEvaluator:
    def __init__(self, rag_service=rag_service_instance):
        self.rag_service = rag_service

    async def evaluate(
        self,
        dataset_path: str,
        *,
        output_dir: str = "reports",
        config: Optional[RetrievalConfigOverride] = None,
        top_k: int = 5,
        fetch_k: Optional[int] = None,
        skip_rewrite: Optional[bool] = None,
        skip_metadata_filter: Optional[bool] = None,
        disable_cache: Optional[bool] = None,
        cache_namespace: Optional[str] = None,
        enable_ragas: bool = False,
        ragas_limit: int = 10,
    ) -> dict[str, Any]:
        config = config or RetrievalConfigOverride(config_name="default", top_k=top_k)
        if fetch_k is not None:
            config.fetch_k = fetch_k
        if skip_rewrite is not None:
            config.skip_rewrite = skip_rewrite
        if skip_metadata_filter is not None:
            config.skip_metadata_filter = skip_metadata_filter
        if disable_cache is not None:
            config.disable_cache = disable_cache
        if cache_namespace is not None:
            config.cache_namespace = cache_namespace
        started_at = iso_now()
        started_monotonic = time.perf_counter()
        dataset = load_jsonl_dataset(dataset_path)
        details: list[dict[str, Any]] = []
        metric_rows: list[dict[str, Optional[float]]] = []
        relevant_label_counts: list[int] = []
        precision_upper_bounds: list[float] = []
        metric_rows_by_task: dict[str, list[dict[str, Optional[float]]]] = {}
        errors: list[str] = []
        ragas_rows: list[dict[str, Optional[float]]] = []
        rerank_diagnostics = {
            "enabled": False,
            "reranker_called": False,
            "called_count": 0,
            "error_count": 0,
            "rerank_error": None,
            "has_rerank_score": False,
            "errors": [],
            "preflight_error": None,
            "provider": None,
            "base_url": None,
            "api_key_present": None,
            "api_key_prefix": None,
            "available": None,
        }

        for index, sample in enumerate(dataset):
            sample_dict = sample.model_dump()
            sample_start = time.perf_counter()
            try:
                result = await self._retrieve(sample=sample, top_k=top_k, config=config)
                latency_ms = (time.perf_counter() - sample_start) * 1000
                row, detail = self._evaluate_single_sample(
                    sample=sample_dict,
                    result=result,
                    latency_ms=latency_ms,
                    top_k=top_k,
                )
                metric_rows.append(row)
                relevant_label_counts.append(relevant_label_count(sample_dict))
                precision_upper_bounds.append(precision_upper_bound_estimate(sample_dict, 5))
                metric_rows_by_task.setdefault(sample.task_type, []).append(row)
                details.append(detail)
                if detail.get("reranker_enabled"):
                    rerank_diagnostics["enabled"] = True
                if detail.get("reranker_called"):
                    rerank_diagnostics["reranker_called"] = True
                    rerank_diagnostics["called_count"] += 1
                if detail.get("reranker_provider") and rerank_diagnostics["provider"] is None:
                    rerank_diagnostics["provider"] = detail["reranker_provider"]
                if detail.get("reranker_base_url") and rerank_diagnostics["base_url"] is None:
                    rerank_diagnostics["base_url"] = detail["reranker_base_url"]
                if detail.get("reranker_api_key_present") is not None and rerank_diagnostics["api_key_present"] is None:
                    rerank_diagnostics["api_key_present"] = detail["reranker_api_key_present"]
                if detail.get("reranker_api_key_prefix") and rerank_diagnostics["api_key_prefix"] is None:
                    rerank_diagnostics["api_key_prefix"] = detail["reranker_api_key_prefix"]
                if detail.get("reranker_available") is not None and rerank_diagnostics["available"] is None:
                    rerank_diagnostics["available"] = detail["reranker_available"]
                if detail.get("rerank_preflight_error") and rerank_diagnostics["preflight_error"] is None:
                    rerank_diagnostics["preflight_error"] = detail["rerank_preflight_error"]
                if detail.get("rerank_error"):
                    rerank_diagnostics["error_count"] += 1
                    rerank_diagnostics["rerank_error"] = rerank_diagnostics["rerank_error"] or detail["rerank_error"]
                    if detail["rerank_error"] not in rerank_diagnostics["errors"]:
                        rerank_diagnostics["errors"].append(detail["rerank_error"])
                if any(source.get("rerank_score") is not None for source in detail.get("retrieved_sources", [])):
                    rerank_diagnostics["has_rerank_score"] = True

                if enable_ragas and len(ragas_rows) < ragas_limit:
                    try:
                        ragas_scores = await evaluation_service.evaluate(
                            query=sample.query,
                            context=result.context,
                            response=result.context,
                        )
                        ragas_rows.append(ragas_scores)
                    except Exception as exc:
                        errors.append(f"RAGAS sample {sample.id} failed: {exc}")
                        enable_ragas = False
            except Exception as exc:
                latency_ms = (time.perf_counter() - sample_start) * 1000
                message = f"{sample.id}: {exc}"
                logger.exception("Retrieval evaluation failed for %s", sample.id)
                errors.append(message)
                details.append(
                    RetrievalEvalDetail(
                        id=sample.id,
                        task_type=sample.task_type,
                        query=sample.query,
                        expected_dish_names=sample.expected_dish_names,
                        expected_chunk_types=sample.expected_chunk_types,
                        context_preview="",
                        latency_ms=round(latency_ms, 3),
                        error=str(exc),
                    ).model_dump()
                )

        duration_seconds = time.perf_counter() - started_monotonic
        metrics = dict(DEFAULT_RETRIEVAL_METRICS)
        metrics.update(aggregate_metrics(metric_rows))
        latencies = [row["latency_ms"] for row in metric_rows if row.get("latency_ms") is not None]
        metrics.update(
            {
                "avg_latency_ms": sum(latencies) / len(latencies) if latencies else None,
                "p50_latency_ms": percentile(latencies, 0.5),
                "p95_latency_ms": percentile(latencies, 0.95),
                "avg_relevant_labels_per_query": (sum(relevant_label_counts) / len(relevant_label_counts)) if relevant_label_counts else None,
                "precision_at_5_upper_bound_estimate": (sum(precision_upper_bounds) / len(precision_upper_bounds)) if precision_upper_bounds else None,
            }
        )
        if ragas_rows:
            metrics.update(
                {
                    "faithfulness": aggregate_metrics(ragas_rows).get("faithfulness"),
                    "answer_relevancy": aggregate_metrics(ragas_rows).get("answer_relevancy"),
                }
            )

        timestamp = utc_timestamp_slug()
        output_root = Path(output_dir)
        summary_path = output_root / f"rag_eval_summary_{timestamp}.json"
        details_path = output_root / f"rag_eval_details_{timestamp}.jsonl"

        failure_examples = [
            {
                "id": item["id"],
                "query": item["query"],
                "expected_dish_names": item.get("expected_dish_names", []),
                "top_sources": [source.get("dish_name") or source.get("doc_id") for source in item.get("retrieved_sources", [])[:3]],
                "reason": item.get("error") or "missed expected dish",
            }
            for item in details
            if item.get("error") or not item.get("recall_at_5")
        ][:10]

        summary = {
            "dataset_path": dataset_path,
            "dataset_size": len(dataset),
            "config_name": config.config_name,
            "started_at": started_at,
            "finished_at": iso_now(),
            "duration_seconds": round(duration_seconds, 3),
            "retrieval_config": self._build_retrieval_config_payload(config=config, top_k=top_k),
            "task_distribution": self._task_distribution(dataset),
            "metrics": metrics,
            "metrics_by_task_type": self._metrics_by_task_type(metric_rows_by_task),
            "rerank_diagnostics": rerank_diagnostics,
            "failure_examples": failure_examples,
            "errors": errors,
            "details_path": str(details_path),
        }

        write_json(summary_path, summary)
        write_jsonl(details_path, details)
        summary["summary_path"] = str(summary_path)
        return summary

    def _evaluate_single_sample(
        self,
        *,
        sample: dict[str, Any],
        result: RetrievalResult,
        latency_ms: float,
        top_k: int,
    ) -> tuple[dict[str, Optional[float]], dict[str, Any]]:
        sources = result.sources[: max(top_k, 10)]
        source_rows = []
        for index, source in enumerate(sources, start=1):
            metadata = source.get("metadata") or {}
            missing = [
                key
                for key in ("doc_id", "dish_name", "chunk_type", "retrieval_score")
                if source.get(key) is None and metadata.get(key) is None
            ]
            source_rows.append(
                {
                    "rank": index,
                    "doc_id": source.get("doc_id") or metadata.get("doc_id"),
                    "parent_id": source.get("parent_id") or metadata.get("parent_id"),
                    "dish_name": source.get("dish_name") or metadata.get("dish_name"),
                    "chunk_type": source.get("chunk_type") or metadata.get("chunk_type"),
                    "source_scope": source.get("source_scope") or metadata.get("source_scope"),
                    "retrieval_score": source.get("retrieval_score") if source.get("retrieval_score") is not None else metadata.get("retrieval_score"),
                    "normalized_retrieval_score": source.get("normalized_retrieval_score") if source.get("normalized_retrieval_score") is not None else metadata.get("normalized_retrieval_score"),
                    "rerank_score": source.get("rerank_score") if source.get("rerank_score") is not None else metadata.get("rerank_score"),
                    "normalized_rerank_score": source.get("normalized_rerank_score") if source.get("normalized_rerank_score") is not None else metadata.get("normalized_rerank_score"),
                    "business_boost": source.get("business_boost") if source.get("business_boost") is not None else metadata.get("business_boost"),
                    "final_score": source.get("final_score") if source.get("final_score") is not None else metadata.get("final_score"),
                    "changed_rank": source.get("changed_rank") if source.get("changed_rank") is not None else metadata.get("changed_rank"),
                    "ranker_type": source.get("ranker_type") or metadata.get("ranker_type"),
                    "ranker_weights": source.get("ranker_weights") or metadata.get("ranker_weights"),
                    "candidate_sources": source.get("candidate_sources") or metadata.get("candidate_sources") or [],
                    "text_preview": source.get("matched_text_preview") or metadata.get("matched_text_preview"),
                    "metadata": metadata,
                    "metadata_missing": missing,
                }
            )

        row = {
            "recall_at_1": recall_at_k(sample, source_rows, 1),
            "recall_at_3": recall_at_k(sample, source_rows, 3),
            "recall_at_5": recall_at_k(sample, source_rows, 5),
            "precision_at_5": precision_at_k(sample, source_rows, 5),
            "success_at_5": success_at_k(sample, source_rows, 5),
            "mrr": reciprocal_rank(sample, source_rows),
            "ndcg_at_5": ndcg_at_k(sample, source_rows, 5),
            "chunk_type_hit_rate": chunk_type_hit_rate(sample, source_rows, 5),
            "keyword_hit_rate": keyword_hit_rate(sample.get("expected_answer_keywords", []), result.context),
            "personal_priority_at_1": personal_priority_at_1(sample, source_rows),
            "constraint_violation_rate": constraint_violation_rate(sample, source_rows, result.context),
            "latency_ms": round(latency_ms, 3),
        }
        detail = RetrievalEvalDetail(
            id=sample["id"],
            task_type=sample["task_type"],
            query=sample["query"],
            expected_doc_ids=sample.get("expected_doc_ids", []),
            expected_parent_ids=sample.get("expected_parent_ids", []),
            expected_dish_names=sample.get("expected_dish_names", []),
            expected_chunk_types=sample.get("expected_chunk_types", []),
            retrieved_sources=source_rows[: max(top_k, 10)],
            context_preview=result.context[:500],
            recall_at_1=row["recall_at_1"] or 0.0,
            recall_at_3=row["recall_at_3"] or 0.0,
            recall_at_5=row["recall_at_5"] or 0.0,
            precision_at_5=row["precision_at_5"] or 0.0,
            success_at_5=row["success_at_5"] or 0.0,
            mrr=row["mrr"] or 0.0,
            ndcg_at_5=row["ndcg_at_5"] or 0.0,
            chunk_type_hit=row["chunk_type_hit_rate"] or 0.0,
            keyword_hit_rate=row["keyword_hit_rate"] or 0.0,
            personal_priority_at_1=row["personal_priority_at_1"],
            constraint_violation=row["constraint_violation_rate"],
            latency_ms=row["latency_ms"],
            retrieval_trace=(result.diagnostics or {}).get("retrieval_traces", []),
            reranker_enabled=bool(((result.diagnostics or {}).get("reranker") or {}).get("enabled")),
            reranker_model=((result.diagnostics or {}).get("reranker") or {}).get("model"),
            reranker_called=bool(((result.diagnostics or {}).get("reranker") or {}).get("called")),
            rerank_error=((result.diagnostics or {}).get("reranker") or {}).get("error"),
            reranked_count=int(((result.diagnostics or {}).get("reranker") or {}).get("reranked_count") or 0),
            reranker_provider=((result.diagnostics or {}).get("reranker") or {}).get("provider"),
            reranker_base_url=((result.diagnostics or {}).get("reranker") or {}).get("base_url"),
            reranker_api_key_present=((result.diagnostics or {}).get("reranker") or {}).get("api_key_present"),
            reranker_api_key_prefix=((result.diagnostics or {}).get("reranker") or {}).get("api_key_prefix"),
            reranker_available=((result.diagnostics or {}).get("reranker") or {}).get("available"),
            rerank_preflight_error=((result.diagnostics or {}).get("reranker") or {}).get("preflight_error"),
        ).model_dump()
        return row, detail

    def _task_distribution(self, dataset) -> dict[str, int]:
        distribution: dict[str, int] = {}
        for sample in dataset:
            distribution[sample.task_type] = distribution.get(sample.task_type, 0) + 1
        return distribution

    def _metrics_by_task_type(
        self,
        metric_rows_by_task: dict[str, list[dict[str, Optional[float]]]],
    ) -> dict[str, dict[str, Optional[float]]]:
        payload: dict[str, dict[str, Optional[float]]] = {}
        for task_type, rows in metric_rows_by_task.items():
            task_metrics = dict(DEFAULT_RETRIEVAL_METRICS)
            task_metrics.update(aggregate_metrics(rows))
            latencies = [row["latency_ms"] for row in rows if row.get("latency_ms") is not None]
            task_metrics.update(
                {
                    "avg_latency_ms": sum(latencies) / len(latencies) if latencies else None,
                    "p50_latency_ms": percentile(latencies, 0.5),
                    "p95_latency_ms": percentile(latencies, 0.95),
                }
            )
            payload[task_type] = task_metrics
        return payload

    def _build_retrieval_config_payload(self, *, config: RetrievalConfigOverride, top_k: int) -> dict[str, Any]:
        reranker_type = config.reranker_type or settings.rag.reranker.type
        reranker_model = None
        if config.use_reranker is not False and settings.rag.reranker.enabled and reranker_type != "none":
            reranker_model = (
                settings.rag.reranker.local_model_name
                if reranker_type == "local"
                else settings.rag.reranker.model_name
            )
        return {
            "top_k": top_k,
            "fetch_k": config.fetch_k if config.fetch_k is not None else top_k * 8,
            "skip_rewrite": config.skip_rewrite,
            "skip_metadata_filter": config.skip_metadata_filter,
            "disable_cache": config.disable_cache,
            "cache_namespace": config.cache_namespace,
            "embedding_model": settings.rag.embedding.model_name,
            "hybrid_search": True,
            "reranker": reranker_model,
            "reranker_type": config.reranker_type or settings.rag.reranker.type,
            "use_intelligent_ranker": config.use_intelligent_ranker,
            "retrieval_mode": config.retrieval_mode,
            "ranker_weights": config.ranker_weights,
            "use_final_score": config.use_final_score,
        }

    async def _retrieve(
        self,
        *,
        sample,
        top_k: int,
        config: RetrievalConfigOverride,
    ) -> RetrievalResult:
        effective_skip_rewrite = sample.skip_rewrite if config.skip_rewrite is None else config.skip_rewrite
        if callable(self.rag_service):
            raw = await self.rag_service(sample.query, top_k=top_k, scope=sample.scope)
            return RetrievalResult(
                original_query=sample.query,
                rewritten_query=sample.query,
                context=raw.get("context", ""),
                documents=[],
                sources=raw.get("sources", []),
            )

        return await self.rag_service.retrieve(
            query=sample.query,
            user_id=sample.user_id,
            conversation_id=None,
            skip_rewrite=effective_skip_rewrite,
            skip_metadata_filter=bool(config.skip_metadata_filter),
            disable_cache=bool(config.disable_cache),
            cache_namespace=config.cache_namespace,
            top_k=top_k,
            fetch_k=config.fetch_k,
            retrieval_mode=config.retrieval_mode,
            use_reranker=config.use_reranker,
            reranker_type=config.reranker_type,
            use_final_score=config.use_final_score,
            use_intelligent_ranker=config.use_intelligent_ranker,
            ranker_weights=config.ranker_weights,
        )
