"""Parsing helpers for subagent outputs."""

from __future__ import annotations

import json
import re

from app.agent.subagents.schemas import validate_subagent_schema

FENCED_JSON_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.IGNORECASE | re.DOTALL)
FENCED_GENERIC_RE = re.compile(r"```\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json_from_text(text: str) -> dict | None:
    if not text:
        return None

    normalized = text.strip()
    for candidate in (normalized,):
        parsed = _try_load_json(candidate)
        if isinstance(parsed, dict):
            return parsed

    for pattern in (FENCED_JSON_RE, FENCED_GENERIC_RE):
        match = pattern.search(text)
        if match:
            parsed = _try_load_json(match.group(1).strip())
            if isinstance(parsed, dict):
                return parsed

    object_text = _extract_first_json_object(text)
    if object_text:
        parsed = _try_load_json(object_text)
        if isinstance(parsed, dict):
            return parsed

    return None


def parse_subagent_result(
    text: str,
    output_schema: str | None = None,
    max_output_chars: int = 6000,
    allow_memory_candidates: bool = False,
) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    limited_text = (text or "")[: max(200, max_output_chars)]
    output_truncated = len(text or "") > max(200, max_output_chars)

    data = extract_json_from_text(text or "")
    if data is None:
        errors.append("Failed to parse JSON from subagent output")
        return {
            "parsed": False,
            "schema": output_schema,
            "data": None,
            "raw_text": limited_text,
            "errors": errors,
            "warnings": warnings,
            "output_truncated": output_truncated,
        }

    normalized_data, schema_errors, schema_warnings = validate_subagent_schema(
        data,
        output_schema,
    )
    errors.extend(schema_errors)
    warnings.extend(schema_warnings)

    if not allow_memory_candidates and "memory_candidates" in normalized_data:
        ignored = normalized_data.get("memory_candidates") or []
        if ignored:
            warnings.append("memory_candidates were ignored because allow_memory_candidates=False")
            normalized_data["ignored_memory_candidates"] = ignored
        normalized_data["memory_candidates"] = []

    return {
        "parsed": True,
        "schema": output_schema,
        "data": normalized_data,
        "raw_text": None,
        "errors": errors,
        "warnings": warnings,
        "output_truncated": output_truncated,
    }


def _try_load_json(text: str) -> dict | list | None:
    try:
        return json.loads(text)
    except Exception:
        return None


def _extract_first_json_object(text: str) -> str | None:
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue

            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start : index + 1]
        start = text.find("{", start + 1)
    return None


__all__ = ["extract_json_from_text", "parse_subagent_result"]
