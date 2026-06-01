from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Optional

from app.agent.database.repository import agent_repository
from app.agent.service import agent_service
from app.rag.evaluation.dataset_loader import load_jsonl_dataset
from app.rag.evaluation.metrics import aggregate_metrics
from app.rag.evaluation.reporting import iso_now, utc_timestamp_slug, write_json, write_jsonl

logger = logging.getLogger(__name__)

DEFAULT_AGENT_METRICS = {
    "rag_tool_call_accuracy": None,
    "rag_tool_precision": None,
    "rag_tool_recall": None,
    "query_resolution_accuracy": None,
    "avg_tool_calls_per_query": None,
    "agent_rag_success_rate": None,
    "latency_ms": None,
}


class AgentRAGEvaluator:
    async def evaluate(
        self,
        dataset_path: str,
        *,
        output_dir: str = "reports",
        limit: Optional[int] = None,
        agent_name: str = "default",
    ) -> dict[str, Any]:
        started_at = iso_now()
        started_monotonic = time.perf_counter()
        dataset = load_jsonl_dataset(dataset_path)
        if limit is not None:
            dataset = dataset[:limit]

        details: list[dict[str, Any]] = []
        rows: list[dict[str, Optional[float]]] = []
        errors: list[str] = []

        for sample in dataset:
            started = time.perf_counter()
            try:
                session = await agent_repository.get_or_create_session(user_id=sample.user_id or "rag-eval-user")
                for turn in sample.history:
                    await agent_repository.save_message(str(session.id), turn.role, turn.content)

                actual_tools: list[str] = []
                actual_tool_query = None
                rag_document_count = 0
                final_answer_parts: list[str] = []

                async for event in agent_service.chat(
                    session_id=str(session.id),
                    user_id=sample.user_id or "rag-eval-user",
                    message=sample.query,
                    agent_name=agent_name,
                    streaming=False,
                ):
                    if not event.startswith("data: "):
                        continue
                    payload = json.loads(event[6:].strip())
                    if payload["type"] == "tool_call":
                        tool_name = payload.get("name")
                        if tool_name:
                            actual_tools.append(tool_name)
                        arguments = payload.get("arguments") or {}
                        if tool_name == "knowledge_base_search":
                            actual_tool_query = arguments.get("query")
                    elif payload["type"] == "tool_result":
                        if payload.get("name") == "knowledge_base_search" and payload.get("success"):
                            result = payload.get("result") or {}
                            rag_document_count = max(rag_document_count, int(result.get("document_count") or 0))
                    elif payload["type"] == "text":
                        final_answer_parts.append(payload.get("content", ""))

                latency_ms = (time.perf_counter() - started) * 1000
                expected_tool = sample.expected_tool
                actual_rag_called = "knowledge_base_search" in actual_tools
                expected_rag_called = expected_tool == "knowledge_base_search"
                query_resolution_hit = self._query_resolution_hit(
                    sample.expected_tool_query_keywords or sample.expected_dish_names,
                    actual_tool_query,
                )
                row = {
                    "rag_tool_call_accuracy": 1.0 if actual_rag_called == expected_rag_called else 0.0,
                    "rag_tool_precision": 1.0 if (not actual_rag_called or expected_rag_called) else 0.0,
                    "rag_tool_recall": 1.0 if (not expected_rag_called or actual_rag_called) else 0.0,
                    "query_resolution_accuracy": query_resolution_hit,
                    "avg_tool_calls_per_query": float(len(actual_tools)),
                    "agent_rag_success_rate": 1.0 if (actual_rag_called and rag_document_count > 0) else 0.0,
                    "latency_ms": round(latency_ms, 3),
                }
                rows.append(row)
                details.append(
                    {
                        "id": sample.id,
                        "query": sample.query,
                        "history": [turn.model_dump() for turn in sample.history],
                        "expected_tool": expected_tool,
                        "actual_tools": actual_tools,
                        "expected_tool_query_keywords": sample.expected_tool_query_keywords,
                        "actual_tool_query": actual_tool_query,
                        "query_resolution_hit": query_resolution_hit,
                        "tool_call_correct": row["rag_tool_call_accuracy"],
                        "rag_document_count": rag_document_count,
                        "final_answer_preview": "".join(final_answer_parts)[:500],
                        "latency_ms": round(latency_ms, 3),
                        "error": None,
                    }
                )
            except Exception as exc:
                logger.exception("Agent evaluation failed for %s", sample.id)
                errors.append(f"{sample.id}: {exc}")
                details.append(
                    {
                        "id": sample.id,
                        "query": sample.query,
                        "history": [turn.model_dump() for turn in sample.history],
                        "expected_tool": sample.expected_tool,
                        "actual_tools": [],
                        "expected_tool_query_keywords": sample.expected_tool_query_keywords,
                        "actual_tool_query": None,
                        "query_resolution_hit": 0.0,
                        "tool_call_correct": 0.0,
                        "rag_document_count": 0,
                        "final_answer_preview": "",
                        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                        "error": str(exc),
                    }
                )

        summary_metrics = dict(DEFAULT_AGENT_METRICS)
        summary_metrics.update(aggregate_metrics(rows))
        timestamp = utc_timestamp_slug()
        output_root = Path(output_dir)
        details_path = output_root / f"agent_rag_eval_details_{timestamp}.jsonl"
        summary_path = output_root / f"agent_rag_eval_summary_{timestamp}.json"
        summary = {
            "dataset_path": dataset_path,
            "dataset_size": len(dataset),
            "started_at": started_at,
            "finished_at": iso_now(),
            "duration_seconds": round(time.perf_counter() - started_monotonic, 3),
            "metrics": summary_metrics,
            "failure_examples": [item for item in details if item.get("error") or not item.get("tool_call_correct")][:10],
            "errors": errors,
            "details_path": str(details_path),
        }
        write_json(summary_path, summary)
        write_jsonl(details_path, details)
        summary["summary_path"] = str(summary_path)
        return summary

    def _query_resolution_hit(self, expected_keywords: list[str], actual_tool_query: Optional[str]) -> float:
        if not expected_keywords:
            return 1.0
        if not actual_tool_query:
            return 0.0
        normalized_query = actual_tool_query.lower()
        return 1.0 if any(keyword.lower() in normalized_query for keyword in expected_keywords if keyword) else 0.0
