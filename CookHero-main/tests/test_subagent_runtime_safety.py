from __future__ import annotations

from app.database.session import _agent_subagent_config_alter_statements


def test_database_compatibility_statements_for_sqlite():
    statements = _agent_subagent_config_alter_statements("sqlite", {"name"})
    assert any("use_when" in statement for statement in statements)
    assert any("allow_memory_candidates" in statement for statement in statements)


def test_database_compatibility_statements_for_postgres():
    statements = _agent_subagent_config_alter_statements("postgresql", {"name"})
    assert any("'[]'::json" in statement for statement in statements)
    assert any("read_only BOOLEAN" in statement for statement in statements)
