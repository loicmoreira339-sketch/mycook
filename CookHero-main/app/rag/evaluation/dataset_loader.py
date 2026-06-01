from __future__ import annotations

import json
from pathlib import Path
from typing import List

from app.rag.evaluation.schemas import RetrievalEvalSample


def load_jsonl_dataset(path: str) -> List[RetrievalEvalSample]:
    samples: List[RetrievalEvalSample] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            samples.append(RetrievalEvalSample.model_validate(json.loads(line)))
    return samples
