from __future__ import annotations

import re
from typing import Iterable

try:
    import jieba  # type: ignore
except ImportError:  # pragma: no cover
    jieba = None


ALIAS_GROUPS: tuple[tuple[str, ...], ...] = (
    ("\u756a\u8304", "\u897f\u7ea2\u67ff"),
    ("\u9e21\u86cb", "\u86cb"),
    ("\u571f\u8c46", "\u9a6c\u94c3\u85af", "\u6d0b\u828b"),
    ("\u5c0f\u8471", "\u8471", "\u9999\u8471"),
    ("\u9752\u6912", "\u8fa3\u6912", "\u5c16\u6912"),
    ("\u732a\u8089", "\u8089"),
    ("\u725b\u8089", "\u80a5\u725b"),
    ("\u7ea2\u85af\u7c89\u4e1d", "\u7c89\u4e1d"),
    ("\u8c46\u8150", "\u65e5\u672c\u8c46\u8150", "\u5185\u916f\u8c46\u8150"),
    ("\u6750\u6599", "\u98df\u6750", "\u539f\u6599", "\u7528\u6599", "\u914d\u6599"),
    ("\u505a\u6cd5", "\u6b65\u9aa4", "\u5236\u4f5c", "\u600e\u4e48\u505a", "\u70f9\u996a"),
    ("\u5c0f\u6280\u5de7", "\u8bc0\u7a8d", "\u6ce8\u610f\u4e8b\u9879"),
)

CANONICAL_MAP: dict[str, str] = {
    alias: group[0]
    for group in ALIAS_GROUPS
    for alias in group
}

METHOD_TERMS: dict[str, tuple[str, ...]] = {
    "air_fryer": ("\u7a7a\u6c14\u70b8\u9505", "\u70b8\u9505"),
    "steam": ("\u84b8", "\u84b8\u83dc", "\u6e05\u84b8"),
    "cold_mix": ("\u51c9\u62cc", "\u51b7\u76d8"),
    "stir_fry": ("\u7092", "\u7092\u83dc", "\u7ffb\u7092", "\u7206\u7092"),
    "boil": ("\u716e", "\u6c34\u716e"),
    "bake": ("\u70e4", "\u7117\u70e4"),
    "fry": ("\u70b8", "\u6cb9\u70b8"),
}

STEP_VERBS: tuple[str, ...] = (
    "\u5207",
    "\u7092",
    "\u716e",
    "\u716e",
    "\u84b8",
    "\u7096",
    "\u70e4",
    "\u7167",
    "\u62cc",
    "\u70ed",
    "\u814c",
    "\u653e",
    "\u52a0\u5165",
    "\u6413\u62cc",
    "\u7ffb\u7092",
    "\u51fa\u9505",
)

PUNCTUATION_MAP = str.maketrans(
    {
        "\r": " ",
        "\n": " ",
        "\t": " ",
        ",": " ",
        "\uff0c": " ",
        "\u3002": " ",
        "\uff1f": " ",
        "?": " ",
        "\uff01": " ",
        "!": " ",
        "\uff1a": " ",
        ":": " ",
        ";": " ",
        "\uff1b": " ",
        "(": " ",
        ")": " ",
        "[": " ",
        "]": " ",
        "{": " ",
        "}": " ",
        "/": " ",
        "\\": " ",
        "|": " ",
        "+": " ",
        "*": " ",
        "\"": " ",
        "'": " ",
        "-": " ",
        "_": " ",
    }
)
SPACE_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")


def normalize_text(text: str) -> str:
    normalized = (text or "").translate(PUNCTUATION_MAP).strip().lower()
    return SPACE_RE.sub(" ", normalized)


def canonicalize_text(text: str) -> str:
    normalized = normalize_text(text)
    for alias, canonical in CANONICAL_MAP.items():
        normalized = normalized.replace(alias, canonical)
    return SPACE_RE.sub(" ", normalized).strip()


def expand_alias_variants(text: str, *, limit: int = 16) -> list[str]:
    base = normalize_text(text)
    if not base:
        return []
    variants = [base]
    seen = {base}
    for group in ALIAS_GROUPS:
        pending = list(variants)
        for item in variants:
            for alias in group:
                if alias not in item:
                    continue
                for replacement in group:
                    candidate = normalize_text(item.replace(alias, replacement))
                    if candidate and candidate not in seen:
                        seen.add(candidate)
                        pending.append(candidate)
                        if len(pending) >= limit:
                            return pending[:limit]
        variants = pending
    return variants[:limit]


def tokenize_text(text: str, *, limit: int = 128, canonicalize: bool = True) -> list[str]:
    normalized = canonicalize_text(text) if canonicalize else normalize_text(text)
    if not normalized:
        return []
    if jieba is not None:
        tokens = [piece.strip() for piece in jieba.cut_for_search(normalized) if piece.strip()]
    else:
        tokens = TOKEN_RE.findall(normalized)
    result: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        cleaned = token.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        result.append(cleaned)
        if len(result) >= limit:
            break
    return result


def extract_query_ingredients(query: str) -> list[str]:
    tokens = tokenize_text(query, limit=48)
    result: list[str] = []
    stopwords = {
        "\u600e\u4e48\u505a",
        "\u505a\u6cd5",
        "\u6b65\u9aa4",
        "\u6750\u6599",
        "\u98df\u6750",
        "\u63a8\u8350",
        "\u83dc\u8c31",
        "\u4ec0\u4e48",
        "\u4e00\u9053",
        "\u5bb6\u5e38\u83dc",
    }
    for token in tokens:
        if len(token) <= 1 or token in stopwords:
            continue
        if token in CANONICAL_MAP.values() or token not in stopwords:
            result.append(token)
    return dedupe(result)


def detect_method_tokens(text: str) -> list[str]:
    normalized = canonicalize_text(text)
    matches: list[str] = []
    for variants in METHOD_TERMS.values():
        for term in variants:
            if term in normalized:
                matches.append(variants[0])
                break
    return dedupe(matches)


def extract_step_verbs(text: str, *, limit: int = 8) -> list[str]:
    normalized = canonicalize_text(text)
    return [verb for verb in STEP_VERBS if verb in normalized][:limit]


def has_alias_language(text: str) -> bool:
    normalized = normalize_text(text)
    return any(alias in normalized for alias in CANONICAL_MAP if alias != CANONICAL_MAP[alias])


def ingredient_overlap(query_ingredients: Iterable[str], candidate_ingredients: Iterable[str]) -> float:
    query_set = {canonicalize_text(item) for item in query_ingredients if item}
    candidate_set = {canonicalize_text(item) for item in candidate_ingredients if item}
    if not query_set or not candidate_set:
        return 0.0
    return len(query_set & candidate_set) / len(query_set)


def dedupe(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = normalize_text(value)
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        result.append(cleaned)
    return result
