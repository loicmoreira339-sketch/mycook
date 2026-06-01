from __future__ import annotations

from typing import Dict, Iterable, List


def ingredient_scores(expected: Iterable[str], predicted: Iterable[str]) -> Dict[str, float]:
    expected_set = set(expected)
    predicted_set = set(predicted)
    hits = len(expected_set & predicted_set)
    precision = hits / len(predicted_set) if predicted_set else 0.0
    recall = hits / len(expected_set) if expected_set else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return {
        "ingredient_precision": precision,
        "ingredient_recall": recall,
        "ingredient_f1": f1,
    }


def parser_summary(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    result: Dict[str, float] = {}
    for key in rows[0]:
        result[key] = sum(row.get(key, 0.0) for row in rows) / len(rows)
    return result
