from __future__ import annotations

import argparse
import asyncio
import logging

from app.database.session import init_db
from app.rag.ingestion.recipe_ingestion_service import recipe_ingestion_service

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Load HowToCook markdown recipes into CookHero RAG.")
    parser.add_argument("--source-path", required=True, help="Path to the HowToCook markdown directory")
    args = parser.parse_args()

    await init_db()
    summary = await recipe_ingestion_service.ingest_howtocook_directory(args.source_path)
    logger.info(
        "HowToCook ingestion finished: documents=%s chunks=%s skipped=%s job_id=%s",
        summary.document_count,
        summary.chunk_count,
        summary.skipped_count,
        summary.job_id,
    )


if __name__ == "__main__":
    asyncio.run(main())
