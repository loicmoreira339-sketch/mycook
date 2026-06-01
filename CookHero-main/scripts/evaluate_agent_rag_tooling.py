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

from app.rag.evaluation.agent_evaluator import AgentRAGEvaluator

logging.basicConfig(level=logging.INFO)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Agent-level RAG tool use and query resolution.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--agent-name", default="default")
    args = parser.parse_args()

    evaluator = AgentRAGEvaluator()
    summary = await evaluator.evaluate(
        args.dataset,
        output_dir=args.output_dir,
        limit=args.limit,
        agent_name=args.agent_name,
    )
    print(json.dumps(summary["metrics"], ensure_ascii=False, indent=2))
    print(summary["summary_path"])


if __name__ == "__main__":
    asyncio.run(main())
