from __future__ import annotations

from app.agent.subagents.result_parser import extract_json_from_text, parse_subagent_result


def test_extract_json_from_plain_json():
    parsed = extract_json_from_text('{"a": 1}')
    assert parsed == {"a": 1}


def test_extract_json_from_fenced_json():
    parsed = extract_json_from_text("```json\n{\"a\": 1}\n```")
    assert parsed == {"a": 1}


def test_extract_json_from_markdown_with_object():
    parsed = extract_json_from_text("Here is the result:\n\n{\"a\": 1, \"b\": 2}\nThanks")
    assert parsed == {"a": 1, "b": 2}


def test_extract_json_from_non_json_returns_none():
    assert extract_json_from_text("not json at all") is None


def test_parse_subagent_result_non_json_returns_safe_payload():
    result = parse_subagent_result("not json", output_schema="meal_plan_research_result_v1")
    assert result["parsed"] is False
    assert result["data"] is None
    assert result["raw_text"] == "not json"


def test_parse_subagent_result_truncates_long_output():
    result = parse_subagent_result("x" * 500, max_output_chars=200)
    assert result["output_truncated"] is True
    assert len(result["raw_text"]) == 200


def test_meal_plan_schema_validation_success():
    result = parse_subagent_result(
        '{"result_type":"meal_plan_research","summary":"ok","assumptions":[],"draft_plan":[],"shopping_list":[],"nutrition_notes":[],"risks":[],"open_questions":[],"memory_candidates":[]}',
        output_schema="meal_plan_research_result_v1",
        allow_memory_candidates=True,
    )
    assert result["parsed"] is True
    assert result["errors"] == []


def test_diet_history_schema_validation_success():
    result = parse_subagent_result(
        '{"result_type":"diet_history_audit","period":{"start":"2026-05-01","end":"2026-05-07"},"summary":"ok","patterns":[],"recommendations":[],"data_quality":{"missing_days":0},"memory_candidates":[]}',
        output_schema="diet_history_audit_result_v1",
        allow_memory_candidates=True,
    )
    assert result["parsed"] is True
    assert result["errors"] == []


def test_result_type_mismatch_returns_warning():
    result = parse_subagent_result(
        '{"result_type":"wrong_type","summary":"ok","assumptions":[],"draft_plan":[],"shopping_list":[],"nutrition_notes":[],"risks":[],"open_questions":[],"memory_candidates":[]}',
        output_schema="meal_plan_research_result_v1",
        allow_memory_candidates=True,
    )
    assert result["parsed"] is True
    assert result["warnings"]


def test_memory_candidates_ignored_when_not_allowed():
    result = parse_subagent_result(
        '{"result_type":"meal_plan_research","summary":"ok","assumptions":[],"draft_plan":[],"shopping_list":[],"nutrition_notes":[],"risks":[],"open_questions":[],"memory_candidates":[{"content":"x"}]}',
        output_schema="meal_plan_research_result_v1",
        allow_memory_candidates=False,
    )
    assert result["parsed"] is True
    assert result["data"]["memory_candidates"] == []
    assert result["data"]["ignored_memory_candidates"]
    assert result["warnings"]
