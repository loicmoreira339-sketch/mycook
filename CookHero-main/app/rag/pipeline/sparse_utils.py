from __future__ import annotations

from typing import Iterable

from app.rag.pipeline.alias_normalizer import (
    canonicalize_text,
    dedupe,
    detect_method_tokens,
    expand_alias_variants,
    extract_query_ingredients,
    extract_step_verbs,
    tokenize_text,
)


SECTION_TERMS: dict[str, tuple[str, ...]] = {
    "summary": ("\u6458\u8981", "\u7b80\u4ecb", "\u6982\u89c8"),
    "ingredients": ("\u98df\u6750", "\u6750\u6599", "\u7528\u6599", "\u539f\u6599", "\u8c03\u6599", "\u914d\u6599"),
    "steps": ("\u505a\u6cd5", "\u6b65\u9aa4", "\u5236\u4f5c", "\u6d41\u7a0b", "\u600e\u4e48\u505a"),
    "tips": ("\u5c0f\u6280\u5de7", "\u8bc0\u7a8d", "\u6ce8\u610f\u4e8b\u9879"),
    "nutrition": ("\u8425\u517b", "\u70ed\u91cf", "\u86cb\u767d\u8d28", "\u8102\u80aa", "\u78b3\u6c34"),
    "full": ("\u5168\u6587", "\u5b8c\u6574\u83dc\u8c31"),
}

QUERY_HINTS: dict[str, tuple[str, ...]] = {
    "recipe_steps": ("\u505a\u6cd5", "\u6b65\u9aa4", "\u5236\u4f5c", "\u600e\u4e48\u505a"),
    "recipe_ingredients": ("\u6750\u6599", "\u98df\u6750", "\u539f\u6599", "\u7528\u6599", "\u914d\u6599", "\u8c03\u6599"),
    "recipe_tips": ("\u5c0f\u6280\u5de7", "\u8bc0\u7a8d", "\u6ce8\u610f\u4e8b\u9879"),
    "recipe_recommendation_by_ingredient": ("\u98df\u6750", "\u63a8\u8350", "\u83dc\u8c31", "\u505a\u4ec0\u4e48"),
    "recipe_recommendation_general": ("\u63a8\u8350", "\u5bb6\u5e38\u83dc", "\u7b80\u5355", "\u65b0\u624b"),
    "recipe_recommendation": ("\u63a8\u8350", "\u5bb6\u5e38\u83dc", "\u7b80\u5355", "\u65b0\u624b"),
    "recipe_nutrition": ("\u8425\u517b", "\u70ed\u91cf", "\u86cb\u767d\u8d28", "\u8102\u80aa", "\u78b3\u6c34"),
    "recipe_difficulty_or_time": ("\u7b80\u5355", "\u65b0\u624b", "\u5feb\u624b", "\u7701\u65f6"),
    "general": ("\u83dc\u8c31", "\u505a\u6cd5"),
}


def build_sparse_query(query: str, *, query_intent: str | None = None) -> str:
    fragments: list[str] = []
    normalized = canonicalize_text(query)
    fragments.extend([normalized, normalized])
    fragments.extend(expand_alias_variants(query))
    fragments.extend(tokenize_text(query, limit=48))
    fragments.extend(extract_query_ingredients(query))
    fragments.extend(detect_method_tokens(query))
    if query_intent:
        fragments.extend(QUERY_HINTS.get(query_intent, ()))
    fragments.extend(_query_specific_expansion(query))
    return " ".join(_limit_fragments(fragments, 96))


def build_sparse_text(
    *,
    dish_name: str,
    category: str,
    difficulty: str,
    ingredient_names: Iterable[str],
    tags: Iterable[str],
    allergens: Iterable[str],
    chunk_type: str,
    chunk_content: str,
    section_title: str = "",
) -> str:
    fragments: list[str] = []
    if dish_name:
        fragments.extend(_repeat(canonicalize_text(dish_name), 3))
        fragments.extend(expand_alias_variants(dish_name))
    if category:
        fragments.extend(_repeat(canonicalize_text(category), 2))
    if difficulty:
        fragments.extend(_repeat(canonicalize_text(difficulty), 2))
    if chunk_type:
        fragments.extend(_repeat(chunk_type, 2))
        fragments.extend(SECTION_TERMS.get(chunk_type, ()))
    if section_title:
        fragments.extend(_repeat(canonicalize_text(section_title), 2))
    for ingredient in ingredient_names:
        canonical = canonicalize_text(ingredient)
        if not canonical:
            continue
        fragments.extend(_repeat(canonical, 3))
        fragments.extend(expand_alias_variants(ingredient))
    for tag in tags:
        if tag:
            fragments.append(canonicalize_text(tag))
    for allergen in allergens:
        if allergen:
            fragments.append(canonicalize_text(allergen))
    fragments.extend(extract_step_verbs(chunk_content))
    fragments.extend(detect_method_tokens(chunk_content))
    fragments.extend(tokenize_text(chunk_content, limit=128))
    return " ".join(_limit_fragments(fragments, 256))


def _query_specific_expansion(query: str) -> list[str]:
    normalized = canonicalize_text(query)
    fragments: list[str] = []
    if any(token in normalized for token in ("\u6750\u6599", "\u98df\u6750", "\u539f\u6599", "\u7528\u6599", "\u914d\u6599", "\u8c03\u6599")):
        fragments.extend(("\u6750\u6599", "\u98df\u6750", "\u539f\u6599", "\u7528\u6599", "\u914d\u6599", "\u8c03\u6599"))
    if any(token in normalized for token in ("\u505a\u6cd5", "\u6b65\u9aa4", "\u5236\u4f5c", "\u600e\u4e48\u505a")):
        fragments.extend(("\u505a\u6cd5", "\u6b65\u9aa4", "\u5236\u4f5c", "\u600e\u4e48\u505a"))
    if any(token in normalized for token in ("\u5c0f\u6280\u5de7", "\u8bc0\u7a8d", "\u6ce8\u610f")):
        fragments.extend(("\u5c0f\u6280\u5de7", "\u8bc0\u7a8d", "\u6ce8\u610f\u4e8b\u9879"))
    if any(token in normalized for token in ("\u63a8\u8350", "\u505a\u4ec0\u4e48", "\u80fd\u505a\u4ec0\u4e48")):
        fragments.extend(("\u63a8\u8350", "\u83dc\u8c31", "\u505a\u4ec0\u4e48"))
    fragments.extend(detect_method_tokens(query))
    return fragments


def _repeat(value: str, count: int) -> list[str]:
    if not value:
        return []
    return [value for _ in range(max(count, 1))]


def _limit_fragments(values: Iterable[str], limit: int) -> list[str]:
    result: list[str] = []
    for value in values:
        cleaned = canonicalize_text(value)
        if not cleaned:
            continue
        result.append(cleaned)
        if len(result) >= limit:
            break
    return result
