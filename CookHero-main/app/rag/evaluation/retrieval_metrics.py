from __future__ import annotations

import math
from typing import Dict, List


def recall_at_k(expected: List[str], predicted: List[str], k: int) -> float:
    if not expected:
        return 0.0
    return len(set(expected) & set(predicted[:k])) / len(set(expected))


def precision_at_k(expected: List[str], predicted: List[str], k: int) -> float:
    top_k = predicted[:k]
    if not top_k:
        return 0.0
    return len(set(expected) & set(top_k)) / len(top_k)


def mrr(expected: List[str], predicted: List[str]) -> float:
    expected_set = set(expected)
    for index, item in enumerate(predicted, start=1):
        if item in expected_set:
            return 1.0 / index
    return 0.0


def ndcg_at_k(expected: List[str], predicted: List[str], k: int) -> float:
    ideal_len = min(len(expected), k)
    if ideal_len == 0:
        return 0.0
    dcg = 0.0
    expected_set = set(expected)
    for idx, item in enumerate(predicted[:k], start=1):
        if item in expected_set:
            dcg += 1.0 / math.log2(idx + 1)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_len + 1))
    return dcg / idcg if idcg else 0.0


def aggregate_scores(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: sum(row.get(key, 0.0) for row in rows) / len(rows) for key in keys}
