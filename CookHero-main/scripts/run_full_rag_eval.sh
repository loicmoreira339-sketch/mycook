#!/usr/bin/env bash
set -euo pipefail

DATASET_PATH="${DATASET_PATH:-tests/fixtures/rag_eval_dataset_generated.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-reports}"
TARGET_SIZE="${TARGET_SIZE:-200}"
TOP_K="${TOP_K:-9}"
AGENT_LIMIT="${AGENT_LIMIT:-100}"

python scripts/build_rag_eval_dataset.py \
  --output "${DATASET_PATH}" \
  --target-size "${TARGET_SIZE}" \
  --source auto \
  --seed 42

python scripts/evaluate_rag.py \
  --dataset "${DATASET_PATH}" \
  --output-dir "${OUTPUT_DIR}" \
  --config-name hybrid_intelligent_rerank \
  --top-k "${TOP_K}"

python scripts/evaluate_rag_ablation.py \
  --dataset "${DATASET_PATH}" \
  --output-dir "${OUTPUT_DIR}" \
  --top-k "${TOP_K}" \
  --configs dense_only,bm25_only,hybrid_fixed,hybrid_intelligent,hybrid_intelligent_rerank

python scripts/evaluate_agent_rag_tooling.py \
  --dataset "${DATASET_PATH}" \
  --output-dir "${OUTPUT_DIR}" \
  --limit "${AGENT_LIMIT}"
