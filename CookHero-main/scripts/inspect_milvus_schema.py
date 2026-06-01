from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.rag.evaluation.reporting import write_json
from app.rag.vector_stores.vector_store_factory import inspect_collection_schema


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect Milvus collection schema and indexes.")
    parser.add_argument("--collection", default=settings.rag.vector_store.collection_names["recipes"])
    parser.add_argument("--output")
    args = parser.parse_args()

    payload = inspect_collection_schema(settings.database.milvus, args.collection)
    if not payload.get("exists"):
        raise RuntimeError(f"Milvus collection does not exist: {args.collection}")

    output_path = args.output or str(
        Path("reports") / f"milvus_schema_inspection_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
    )
    write_json(output_path, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(output_path)


if __name__ == "__main__":
    main()
