from __future__ import annotations

import math
from statistics import mean
from typing import Any, Iterable, Optional


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()


def _source_matches(source: dict[str, Any], sample: dict[str, Any]) -> bool:
    expected_doc_ids = {_normalize_text(item) for item in sample.get("expected_doc_ids", []) if item}
    expected_parent_ids = {_normalize_text(item) for item in sample.get("expected_parent_ids", []) if item}
    expected_dish_names = {_normalize_text(item) for item in sample.get("expected_dish_names", []) if item}

    doc_id = _normalize_text(source.get("doc_id"))
    parent_id = _normalize_text(source.get("parent_id"))
    dish_name = _normalize_text(source.get("dish_name"))

    if expected_doc_ids and doc_id and doc_id in expected_doc_ids:
        return True
    if expected_parent_ids and parent_id and parent_id in expected_parent_ids:
        return True
    if expected_dish_names and dish_name and dish_name in expected_dish_names:
        return True
    return False


def recall_at_k(sample: dict[str, Any], sources: list[dict[str, Any]], k: int) -> float:
    return 1.0 if any(_source_matches(item, sample) for item in sources[:k]) else 0.0


def precision_at_k(sample: dict[str, Any], sources: list[dict[str, Any]], k: int) -> float:
    top_sources = sources[:k]
    if not top_sources:
        return 0.0
    hits = sum(1 for item in top_sources if _source_matches(item, sample))
    return hits / len(top_sources)


def success_at_k(sample: dict[str, Any], sources: list[dict[str, Any]], k: int) -> float:
    return recall_at_k(sample, sources, k)


def reciprocal_rank(sample: dict[str, Any], sources: list[dict[str, Any]]) -> float:
    for index, item in enumerate(sources, start=1):
        if _source_matches(item, sample):
            return 1.0 / index
    return 0.0


def ndcg_at_k(sample: dict[str, Any], sources: list[dict[str, Any]], k: int) -> float:
    if k <= 0:
        return 0.0
    dcg = 0.0
    for index, item in enumerate(sources[:k], start=1):
        if _source_matches(item, sample):
            dcg += 1.0 / math.log2(index + 1)
    if dcg <= 0.0:
        return 0.0

    relevant_items = set()
    relevant_items.update(_normalize_text(item) for item in sample.get("expected_doc_ids", []) if item)
    relevant_items.update(_normalize_text(item) for item in sample.get("expected_parent_ids", []) if item)
    relevant_items.update(_normalize_text(item) for item in sample.get("expected_dish_names", []) if item)
    ideal_len = min(len({item for item in relevant_items if item}), k)
    if ideal_len <= 0:
        return 0.0
    idcg = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_len + 1))
    if idcg <= 0.0:
        return 0.0
    if dcg > idcg + 1e-9:
        dcg = idcg
    return min(dcg / idcg, 1.0)


def chunk_type_hit_rate(sample: dict[str, Any], sources: list[dict[str, Any]], k: int = 5) -> float:
    expected = {_normalize_text(item) for item in sample.get("expected_chunk_types", []) if item}
    if not expected:
        return 0.0
    for item in sources[:k]:
        metadata = item.get("metadata") or {}
        observed = (
            item.get("chunk_type")
            or metadata.get("chunk_type")
            or metadata.get("matched_chunk_type")
        )
        if _normalize_text(observed) in expected:
            return 1.0
    return 0.0


def keyword_hit_rate(expected_keywords: list[str], context: str) -> float:
    if not expected_keywords:
        return 0.0
    normalized_context = _normalize_text(context)
    hits = sum(1 for keyword in expected_keywords if _normalize_text(keyword) in normalized_context)
    return hits / len(expected_keywords)


def personal_priority_at_1(sample: dict[str, Any], sources: list[dict[str, Any]]) -> Optional[float]:
    if sample.get("scope") != "personal":
        return None
    if not sources:
        return 0.0
    return 1.0 if _normalize_text(sources[0].get("source_scope")) == "personal" else 0.0


def constraint_violation_rate(sample: dict[str, Any], sources: list[dict[str, Any]], context: str) -> Optional[float]:
    forbidden = sample.get("forbidden_ingredients") or []
    if not forbidden:
        return None
    haystacks = [_normalize_text(context)]
    for item in sources:
        metadata = item.get("metadata") or {}
        haystacks.extend(
            [
                _normalize_text(item.get("dish_name")),
                _normalize_text(item.get("chunk_type")),
                _normalize_text(metadata.get("ingredients_text")),
                _normalize_text(metadata.get("allergens_text")),
                _normalize_text(metadata.get("matched_text_preview")),
            ]
        )
    joined = "\n".join(filter(None, haystacks))
    violation = any(_normalize_text(keyword) in joined for keyword in forbidden)
    return 1.0 if violation else 0.0


def percentile(values: list[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = (len(ordered) - 1) * pct
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    weight = index - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def average(values: Iterable[Optional[float]]) -> Optional[float]:
    filtered = [value for value in values if value is not None]
    if not filtered:
        return None
    return mean(filtered)


def aggregate_metrics(rows: list[dict[str, Optional[float]]]) -> dict[str, Optional[float]]:
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row.keys()})
    return {key: average(row.get(key) for row in rows) for key in keys}


def relevant_label_count(sample: dict[str, Any]) -> int:
    relevant_items = set()
    relevant_items.update(_normalize_text(item) for item in sample.get("expected_doc_ids", []) if item)
    relevant_items.update(_normalize_text(item) for item in sample.get("expected_parent_ids", []) if item)
    relevant_items.update(_normalize_text(item) for item in sample.get("expected_dish_names", []) if item)
    return len({item for item in relevant_items if item})


def precision_upper_bound_estimate(sample: dict[str, Any], k: int) -> float:
    if k <= 0:
        return 0.0
    return min(relevant_label_count(sample), k) / k
