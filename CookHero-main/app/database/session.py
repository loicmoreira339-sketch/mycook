# app/database/session.py
"""
Async database session management for CookHero.
Provides session factory and dependency injection for FastAPI.
"""

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Optional

from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from app.config import settings
from app.database.models import Base

logger = logging.getLogger(__name__)

_engine: Optional[AsyncEngine] = None
async_session_factory: Optional[async_sessionmaker[AsyncSession]] = None


# ==================== Background Thread Database Support ====================
# Separate engine and session factory for use in background threads
# (e.g., LLM usage logging callbacks that run in a different event loop)

_background_engine: Optional[AsyncEngine] = None
_background_session_factory: Optional[async_sessionmaker[AsyncSession]] = None


def _ensure_main_session_factory() -> async_sessionmaker[AsyncSession]:
    global _engine, async_session_factory

    if async_session_factory is None:
        _engine = create_async_engine(
            settings.database.postgres.async_url,
            pool_size=settings.database.postgres.pool_size,
            max_overflow=settings.database.postgres.max_overflow,
            pool_timeout=settings.database.postgres.pool_timeout,
            pool_recycle=settings.database.postgres.pool_recycle,
            echo=settings.database.postgres.echo,
        )
        async_session_factory = async_sessionmaker(
            bind=_engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )
    return async_session_factory


def get_background_session_factory() -> async_sessionmaker[AsyncSession]:
    """
    Get or create a session factory for use in background threads.

    This creates a separate database engine that can be used from
    a different event loop than the main FastAPI application.
    """
    global _background_engine, _background_session_factory

    if _background_session_factory is None:
        _background_engine = create_async_engine(
            settings.database.postgres.async_url,
            pool_size=2,  # Smaller pool for background operations
            max_overflow=2,
            pool_timeout=30,
            pool_recycle=settings.database.postgres.pool_recycle,
            echo=False,
        )
        _background_session_factory = async_sessionmaker(
            bind=_background_engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )

    return _background_session_factory


@asynccontextmanager
async def get_background_session_context() -> AsyncGenerator[AsyncSession, None]:
    """Context manager for background thread session handling."""
    factory = get_background_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def close_background_db() -> None:
    """Close background database connections."""
    global _background_engine, _background_session_factory
    if _background_engine is not None:
        await _background_engine.dispose()
        _background_engine = None
        _background_session_factory = None
        logger.info("Background database connections closed.")


# ==================== Main Database Functions ====================


async def init_db() -> None:
    """Initialize database schema (create tables if not exist)."""
    global _engine
    _ensure_main_session_factory()
    assert _engine is not None
    async with _engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(ensure_agent_subagent_config_columns)
        await conn.run_sync(ensure_knowledge_document_columns)
    logger.info("Database tables initialized.")


async def close_db() -> None:
    """Close database connections."""
    global _engine, async_session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        async_session_factory = None
        logger.info("Database connections closed.")


async def get_async_session() -> AsyncGenerator[AsyncSession, None]:
    """Dependency injection for async database session."""
    factory = _ensure_main_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


@asynccontextmanager
async def get_session_context() -> AsyncGenerator[AsyncSession, None]:
    """Context manager for manual session handling."""
    factory = _ensure_main_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


def ensure_agent_subagent_config_columns(sync_conn) -> None:
    inspector = inspect(sync_conn)
    if "agent_subagent_configs" not in inspector.get_table_names():
        return

    existing_columns = {column["name"] for column in inspector.get_columns("agent_subagent_configs")}
    dialect = sync_conn.dialect.name
    for statement in _agent_subagent_config_alter_statements(dialect, existing_columns):
        sync_conn.execute(text(statement))


def ensure_knowledge_document_columns(sync_conn) -> None:
    inspector = inspect(sync_conn)
    if "knowledge_documents" not in inspector.get_table_names():
        return

    existing_columns = {column["name"] for column in inspector.get_columns("knowledge_documents")}
    for statement in _knowledge_document_alter_statements(sync_conn.dialect.name, existing_columns):
        sync_conn.execute(text(statement))


def _knowledge_document_alter_statements(
    dialect: str,
    existing_columns: set[str],
) -> list[str]:
    json_type = "JSONB" if dialect == "postgresql" else "JSON"
    defaults = {
        "source_scope": "ALTER TABLE knowledge_documents ADD COLUMN source_scope VARCHAR(32) NOT NULL DEFAULT 'global'",
        "content_hash": "ALTER TABLE knowledge_documents ADD COLUMN content_hash VARCHAR(64)",
        "recipe_metadata": f"ALTER TABLE knowledge_documents ADD COLUMN recipe_metadata {json_type}",
        "parse_status": "ALTER TABLE knowledge_documents ADD COLUMN parse_status VARCHAR(32)",
        "parse_warnings": f"ALTER TABLE knowledge_documents ADD COLUMN parse_warnings {json_type}",
    }
    return [statement for name, statement in defaults.items() if name not in existing_columns]


def _agent_subagent_config_alter_statements(
    dialect: str,
    existing_columns: set[str],
) -> list[str]:
    if dialect == "postgresql":
        defaults = {
            "use_when": "ALTER TABLE agent_subagent_configs ADD COLUMN use_when JSON NOT NULL DEFAULT '[]'::json",
            "do_not_use_when": "ALTER TABLE agent_subagent_configs ADD COLUMN do_not_use_when JSON NOT NULL DEFAULT '[]'::json",
            "context_profile": "ALTER TABLE agent_subagent_configs ADD COLUMN context_profile VARCHAR(64) DEFAULT 'main_agent_context'",
            "read_only": "ALTER TABLE agent_subagent_configs ADD COLUMN read_only BOOLEAN NOT NULL DEFAULT true",
            "output_schema": "ALTER TABLE agent_subagent_configs ADD COLUMN output_schema VARCHAR(128)",
            "max_output_chars": "ALTER TABLE agent_subagent_configs ADD COLUMN max_output_chars INTEGER NOT NULL DEFAULT 6000",
            "allow_memory_candidates": "ALTER TABLE agent_subagent_configs ADD COLUMN allow_memory_candidates BOOLEAN NOT NULL DEFAULT false",
        }
    else:
        defaults = {
            "use_when": "ALTER TABLE agent_subagent_configs ADD COLUMN use_when JSON NOT NULL DEFAULT '[]'",
            "do_not_use_when": "ALTER TABLE agent_subagent_configs ADD COLUMN do_not_use_when JSON NOT NULL DEFAULT '[]'",
            "context_profile": "ALTER TABLE agent_subagent_configs ADD COLUMN context_profile VARCHAR(64) DEFAULT 'main_agent_context'",
            "read_only": "ALTER TABLE agent_subagent_configs ADD COLUMN read_only BOOLEAN NOT NULL DEFAULT 1",
            "output_schema": "ALTER TABLE agent_subagent_configs ADD COLUMN output_schema VARCHAR(128)",
            "max_output_chars": "ALTER TABLE agent_subagent_configs ADD COLUMN max_output_chars INTEGER NOT NULL DEFAULT 6000",
            "allow_memory_candidates": "ALTER TABLE agent_subagent_configs ADD COLUMN allow_memory_candidates BOOLEAN NOT NULL DEFAULT 0",
        }

    return [
        statement
        for column_name, statement in defaults.items()
        if column_name not in existing_columns
    ]
