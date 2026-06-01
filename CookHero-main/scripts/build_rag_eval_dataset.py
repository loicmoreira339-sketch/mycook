from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.evaluation.dataset_builder import RAGEvalDatasetBuilder

logging.basicConfig(level=logging.INFO)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Build a real RAG evaluation dataset from knowledge sources.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--target-size", type=int, default=200)
    parser.add_argument("--source", default="auto", choices=["auto", "postgres", "markdown"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-parse-quality", type=float, default=0.0)
    parser.add_argument("--include-multiturn", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-constraints", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    builder = RAGEvalDatasetBuilder(seed=args.seed, min_parse_quality=args.min_parse_quality)
    summary = await builder.build_dataset(
        output_path=args.output,
        target_size=args.target_size,
        source=args.source,
        include_multiturn=args.include_multiturn,
        include_constraints=args.include_constraints,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
