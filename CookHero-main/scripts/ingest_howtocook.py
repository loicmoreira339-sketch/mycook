from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import delete, select

from app.config import settings
from app.database.document_repository import document_repository
from app.database.models import KnowledgeDocumentModel
from app.database.session import get_session_context, init_db
from app.rag.ingestion.recipe_ingestion_service import recipe_ingestion_service
from app.rag.vector_stores.vector_store_factory import inspect_collection_schema

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class IngestStats:
    parsed: int = 0
    inserted: int = 0
    updated: int = 0
    indexed: int = 0
    indexed_documents: int = 0
    indexed_chunks: int = 0
    skipped: int = 0
    failed: int = 0


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest real HowToCook markdown files into PostgreSQL and Milvus."
    )
    parser.add_argument(
        "--source",
        default=str(Path(settings.rag.paths.base_data_path)),
        help="Path to the HowToCook root directory. Defaults to config.yml paths.base_data_path.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete existing HowToCook recipe rows and recipe chunks before re-ingesting.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip files whose source path already exists in knowledge_documents.",
    )
    args = parser.parse_args()

    source_root = Path(args.source)
    if not source_root.exists():
        raise FileNotFoundError(f"HowToCook source path does not exist: {source_root}")

    markdown_files = sorted(source_root.rglob("*.md"))
    if not markdown_files:
        raise FileNotFoundError(f"No markdown files found under: {source_root}")

    await init_db()
    if args.rebuild:
        await rebuild_howtocook_records(source_root)

    stats = IngestStats()
    for md_file in markdown_files:
        try:
            existing = await recipe_ingestion_service.repository.get_by_source(
                source=str(md_file),
                user_id=None,
            )
            if args.skip_existing and existing:
                stats.skipped += 1
                continue

            markdown_text = md_file.read_text(encoding="utf-8")
            parsed_recipe = recipe_ingestion_service.parser.parse(
                markdown_text=markdown_text,
                source=str(md_file),
                source_type="howtocook",
                source_scope="global",
                file_name=md_file.name,
            )
            stats.parsed += 1
            if not _looks_like_recipe(parsed_recipe):
                stats.skipped += 1
                logger.info("Skipping non-recipe markdown: %s", md_file)
                continue

            before_doc_id = str(existing.id) if existing else None
            before_hash = getattr(existing, "content_hash", None) if existing else None
            summary = await recipe_ingestion_service.ingest_markdown_document(
                markdown_text=markdown_text,
                source=str(md_file),
                source_type="howtocook",
                source_scope="global",
                file_name=md_file.name,
            )
            if summary.skipped_count:
                stats.skipped += summary.skipped_count
                continue

            if before_doc_id is None:
                stats.inserted += 1
            elif before_hash != parsed_recipe.content_hash:
                stats.updated += 1

            stats.indexed += summary.document_count
            stats.indexed_documents += summary.document_count
            stats.indexed_chunks += summary.chunk_count
        except Exception:
            stats.failed += 1
            logger.exception("Failed to ingest markdown file: %s", md_file)

    logger.info("HowToCook ingestion summary: %s", asdict(stats))
    await document_repository.init_all_metadata_cache(force_reload=True)
    logger.info(
        "Recipes collection schema after ingestion: %s",
        inspect_collection_schema(
            settings.database.milvus,
            settings.rag.vector_store.collection_names["recipes"],
        ),
    )
    print(asdict(stats))


async def rebuild_howtocook_records(source_root: Path) -> None:
    existing_rows = await list_howtocook_rows(source_root)
    if not existing_rows:
        logger.info("No existing HowToCook records found to rebuild.")
    else:
        logger.info("Rebuild requested. Removing %d existing HowToCook rows.", len(existing_rows))

    schema_payload = recipe_ingestion_service.rag_service.rebuild_vector_store("recipes")
    logger.info("Rebuilt recipes collection schema: %s", schema_payload)

    async with get_session_context() as session:
        stmt = delete(KnowledgeDocumentModel).where(
            KnowledgeDocumentModel.source_type == "howtocook"
        )
        await session.execute(stmt)
    await document_repository.init_all_metadata_cache(force_reload=True)


async def list_howtocook_rows(source_root: Path) -> list[KnowledgeDocumentModel]:
    async with get_session_context() as session:
        stmt = select(KnowledgeDocumentModel).where(
            KnowledgeDocumentModel.source_type == "howtocook",
            KnowledgeDocumentModel.source.like(f"{source_root}%"),
        )
        result = await session.execute(stmt)
        return list(result.scalars().all())


def _looks_like_recipe(parsed_recipe) -> bool:
    has_steps = bool(getattr(parsed_recipe, "steps", None))
    has_ingredients = bool(getattr(parsed_recipe, "ingredients", None))
    dish_name = (getattr(parsed_recipe, "dish_name", "") or "").strip()
    return bool(dish_name) and (has_steps or has_ingredients)


if __name__ == "__main__":
    asyncio.run(main())
