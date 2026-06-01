# RAG Evaluation Guide

This guide walks through the real CookHero RAG evaluation flow from a clean machine.

## 1. Install Python Dependencies

The project currently uses `requirements.txt` as the source of truth.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Key runtime dependencies for real RAG evaluation are already listed there, including:

- `asyncpg`
- `pymilvus`
- `langchain-milvus`
- `langchain-huggingface`
- `redis`
- `sentence-transformers`
- `ragas`

## 2. Prepare Environment Variables

Copy the example file and fill in real secrets:

```bash
cp .env.example .env
```

Minimum values to set for RAG evaluation:

- `DATABASE_PASSWORD`
- `REDIS_PASSWORD` if your Redis instance is password-protected
- `MILVUS_USER` and `MILVUS_PASSWORD` if your Milvus instance uses auth
- `LLM_API_KEY`
- `FAST_LLM_API_KEY` when `config.yml` fast models need a separate provider key
- `RERANKER_API_KEY` for the selected reranker provider
- `BAILIAN_API_KEY` or `DASHSCOPE_API_KEY` as provider-specific fallback for the default `reranker.type = bailian`
- `SILICONFLOW_API_KEY` only as a backward-compatible fallback for `reranker.type = siliconflow`

Notes:

- Database hosts and ports are configured in [config.yml](/d:/agent项目/CookHero改进版本/CookHero-main/config.yml).
- The default markdown source path is `paths.base_data_path: data/HowToCook`.
- The default reranker configuration uses Alibaba Cloud Bailian / DashScope.
- When `reranker.type = bailian`, `RERANKER_API_KEY` can be an Alibaba Cloud Bailian / DashScope API key.
- The default rerank model is `gte-rerank-v2`; the model name is not the API key itself.
- When `reranker.type = siliconflow`, `RERANKER_API_KEY` must be a SiliconFlow platform API key.
- If rerank evaluation still reports `reranker_authentication_failed` or `reranker_api_key_suspect`, rotate or replace the key before trusting rerank metrics.

## 3. Start PostgreSQL, Redis, and Milvus

The repository now provides a root-level developer compose file:

```bash
docker compose up -d postgres redis etcd minio milvus
```

This should expose:

- PostgreSQL on `localhost:5432`
- Redis on `localhost:6379`
- Milvus gRPC on `localhost:19530`
- Milvus HTTP on `localhost:9091`

If you need to inspect health:

```bash
docker compose ps
```

## 4. Prepare the HowToCook Markdown Source

Place the real repository contents under:

```text
data/HowToCook
```

Expected structure:

```text
data/HowToCook/dishes/**/*.md
data/HowToCook/tips/**/*.md
```

If the directory is missing, the dataset builder will fail instead of fabricating data.

## 5. Ingest HowToCook into PostgreSQL and Milvus

Use the dedicated ingestion script:

```bash
python scripts/ingest_howtocook.py \
  --source data/HowToCook
```

Useful flags:

- `--rebuild`: delete existing HowToCook rows and recipe chunks before re-ingesting
- `--skip-existing`: skip files already present in `knowledge_documents`

Example full rebuild:

```bash
python scripts/ingest_howtocook.py \
  --source data/HowToCook \
  --rebuild
```

The script reports:

- `parsed`
- `inserted`
- `updated`
- `indexed_documents`
- `indexed_chunks`
- `skipped`
- `failed`

## 6. Build the Evaluation Dataset

Generate a real JSONL dataset from PostgreSQL first, then markdown fallback if PostgreSQL is unavailable:

```bash
python scripts/build_rag_eval_dataset.py \
  --output tests/fixtures/rag_eval_dataset_generated.jsonl \
  --target-size 200 \
  --source auto \
  --seed 42
```

Optional flags:

- `--min-parse-quality`
- `--include-multiturn`
- `--include-constraints`

## 7. Run Retrieval-Level Evaluation

```bash
python scripts/evaluate_rag.py \
  --dataset tests/fixtures/rag_eval_dataset_generated.jsonl \
  --output-dir reports \
  --config-name hybrid_intelligent_rerank \
  --top-k 9 \
  --skip-rewrite \
  --skip-metadata-filter
```

Optional RAGAS scoring for a limited subset:

```bash
python scripts/evaluate_rag.py \
  --dataset tests/fixtures/rag_eval_dataset_generated.jsonl \
  --output-dir reports \
  --config-name hybrid_intelligent_rerank \
  --top-k 9 \
  --skip-rewrite \
  --skip-metadata-filter \
  --enable-ragas \
  --ragas-limit 10
```

## 8. Run Retrieval Ablation Evaluation

```bash
python scripts/evaluate_rag_ablation.py \
  --dataset tests/fixtures/rag_eval_dataset_generated.jsonl \
  --output-dir reports \
  --top-k 9 \
  --configs dense_only,bm25_only,hybrid_fixed,hybrid_intelligent,hybrid_intelligent_rerank \
  --skip-rewrite \
  --skip-metadata-filter
```

## 9. Run Agent-Level RAG Tooling Evaluation

```bash
python scripts/evaluate_agent_rag_tooling.py \
  --dataset tests/fixtures/rag_eval_dataset_generated.jsonl \
  --output-dir reports \
  --limit 100
```

## 10. Run the Full Evaluation Pipeline

For a single-command flow:

```bash
bash scripts/run_full_rag_eval.sh
```

Environment overrides supported by the script:

- `DATASET_PATH`
- `OUTPUT_DIR`
- `TARGET_SIZE`
- `TOP_K`
- `AGENT_LIMIT`

## 11. Expected Failure Modes

The evaluation scripts intentionally fail loudly when real dependencies are unavailable.

Common blockers:

- `No module named 'asyncpg'`: Python dependency missing
- `No module named 'langchain_huggingface'`: embedding dependency missing
- PostgreSQL connection refused: database not running
- Milvus connection error: vector store not running or wrong credentials
- Redis connection error: cache backend unavailable
- `data/HowToCook` missing: markdown fallback source unavailable

The scripts do not fabricate success metrics when these failures occur.
