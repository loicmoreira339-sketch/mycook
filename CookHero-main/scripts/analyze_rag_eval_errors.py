from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.evaluation.metrics import aggregate_metrics
from app.rag.evaluation.reporting import write_json
from app.rag.pipeline.alias_normalizer import canonicalize_text, extract_query_ingredients, has_alias_language, ingredient_overlap


def _load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_jsonl(path: str) -> list[dict]:
    rows: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _source_matches(source: dict, row: dict) -> bool:
    expected_doc_ids = {canonicalize_text(item) for item in row.get("expected_doc_ids", []) if item}
    expected_parent_ids = {canonicalize_text(item) for item in row.get("expected_parent_ids", []) if item}
    expected_dish_names = {canonicalize_text(item) for item in row.get("expected_dish_names", []) if item}
    return any(
        [
            canonicalize_text(source.get("doc_id")) in expected_doc_ids if expected_doc_ids else False,
            canonicalize_text(source.get("parent_id")) in expected_parent_ids if expected_parent_ids else False,
            canonicalize_text(source.get("dish_name")) in expected_dish_names if expected_dish_names else False,
        ]
    )


def _classify_error(row: dict) -> str:
    sources = row.get("retrieved_sources") or []
    top5 = sources[:5]
    query = row.get("query", "")
    task_type = row.get("task_type", "")
    expected_chunk_types = {canonicalize_text(item) for item in row.get("expected_chunk_types", []) if item}
    expected_names = {canonicalize_text(item) for item in row.get("expected_dish_names", []) if item}
    query_ingredients = extract_query_ingredients(query)

    if any(_source_matches(source, row) for source in sources[5:]):
        return "ranking_error"
    if any(
        canonicalize_text(source.get("dish_name")) in expected_names and canonicalize_text(source.get("chunk_type")) not in expected_chunk_types
        for source in top5
        if expected_names and expected_chunk_types
    ):
        return "chunk_type_mismatch"
    if task_type == "recipe_recommendation_general":
        return "general_recommendation_error"
    if task_type in {"recipe_recommendation_by_ingredient", "recipe_ingredients"}:
        overlap_scores = []
        for source in top5:
            ingredients = str((source.get("metadata") or {}).get("ingredients_text") or "").split("|")
            overlap_scores.append(ingredient_overlap(query_ingredients, ingredients))
        if overlap_scores and max(overlap_scores) <= 0.0:
            return "ingredient_match_miss"
    if has_alias_language(query):
        return "alias_mismatch"
    if any(canonicalize_text(source.get("dish_name")) in expected_names for source in top5):
        return "exact_dish_name_miss"
    return "candidate_recall_error"


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze retrieval evaluation misses and error types.")
    parser.add_argument("--summary", required=True)
    parser.add_argument("--details", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    summary = _load_json(args.summary)
    details = _load_jsonl(args.details)

    misses = [row for row in details if not row.get("recall_at_5")]
    task_rows: dict[str, list[dict]] = defaultdict(list)
    for row in details:
        task_rows[row.get("task_type", "unknown")].append(row)

    metrics_by_task_type = {
        task_type: aggregate_metrics(
            [
                {
                    "recall_at_1": row.get("recall_at_1"),
                    "recall_at_3": row.get("recall_at_3"),
                    "recall_at_5": row.get("recall_at_5"),
                    "mrr": row.get("mrr"),
                    "ndcg_at_5": row.get("ndcg_at_5"),
                    "keyword_hit_rate": row.get("keyword_hit_rate"),
                    "chunk_type_hit_rate": row.get("chunk_type_hit"),
                }
                for row in rows
            ]
        )
        for task_type, rows in task_rows.items()
    }

    error_counter = Counter()
    miss_examples = []
    for row in misses:
        error_type = _classify_error(row)
        error_counter[error_type] += 1
        miss_examples.append(
            {
                "id": row.get("id"),
                "query": row.get("query"),
                "task_type": row.get("task_type"),
                "error_type": error_type,
                "expected_dish_names": row.get("expected_dish_names", []),
                "expected_parent_ids": row.get("expected_parent_ids", []),
                "expected_doc_ids": row.get("expected_doc_ids", []),
                "expected_chunk_types": row.get("expected_chunk_types", []),
                "expected_answer_keywords": row.get("expected_answer_keywords", []),
                "retrieved_top10_sources": [
                    {
                        "dish_name": source.get("dish_name"),
                        "parent_id": source.get("parent_id"),
                        "doc_id": source.get("doc_id"),
                        "chunk_type": source.get("chunk_type"),
                        "retrieval_score": source.get("retrieval_score"),
                        "rerank_score": source.get("rerank_score"),
                        "final_score": source.get("final_score"),
                        "text_preview": source.get("text_preview") or source.get("metadata", {}).get("matched_text_preview"),
                    }
                    for source in (row.get("retrieved_sources") or [])[:10]
                ],
            }
        )

    total_misses = len(misses)
    payload = {
        "summary_path": args.summary,
        "details_path": args.details,
        "dataset_size": summary.get("dataset_size"),
        "top5_miss_count": total_misses,
        "top5_miss_rate": (total_misses / len(details)) if details else 0.0,
        "metrics_by_task_type": metrics_by_task_type,
        "error_type_distribution": {
            key: {
                "count": count,
                "ratio": (count / total_misses) if total_misses else 0.0,
            }
            for key, count in error_counter.items()
        },
        "top5_miss_examples": miss_examples[:5],
    }
    write_json(Path(args.output), payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
