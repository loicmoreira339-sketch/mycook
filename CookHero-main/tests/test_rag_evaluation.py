from app.rag.evaluation.dataset_loader import load_jsonl_dataset
from app.rag.evaluation.evaluator import OfflineRAGEvaluator, RetrievalConfigOverride
from app.rag.evaluation.parser_metrics import ingredient_scores
from app.rag.evaluation.retrieval_metrics import mrr, recall_at_k
from app.services.rag_service import RetrievalResult


def test_retrieval_metrics_basic_math():
    assert recall_at_k(["a", "b"], ["b", "c"], 1) == 0.5
    assert mrr(["x", "b"], ["a", "b", "x"]) == 0.5


def test_parser_metrics_precision_recall_f1():
    metrics = ingredient_scores(["鸡蛋", "番茄"], ["鸡蛋", "盐"])
    assert metrics["ingredient_precision"] == 0.5
    assert metrics["ingredient_recall"] == 0.5
    assert metrics["ingredient_f1"] == 0.5


def test_dataset_loader_reads_jsonl():
    dataset = load_jsonl_dataset("tests/fixtures/rag_eval_dataset.jsonl")
    assert dataset[0].id == "q001"
    generated = load_jsonl_dataset("tests/fixtures/rag_eval_dataset_generated.jsonl")
    assert generated
    assert generated[0].task_type in {
        "recipe_steps",
        "recipe_ingredients",
        "recipe_recommendation_by_ingredient",
        "recipe_recommendation_general",
        "recipe_tips",
        "recipe_nutrition",
        "recipe_difficulty_or_time",
        "constraint_query",
        "multi_turn_reference",
    }


async def _fake_retriever(query: str, top_k: int, scope: str):
    return {
        "context": "番茄 鸡蛋 翻炒",
        "sources": [
            {
                "doc_id": "doc-1",
                "chunk_type": "steps",
                "source_scope": "global",
            }
        ],
    }


def test_evaluator_outputs_report():
    import asyncio

    evaluator = OfflineRAGEvaluator(_fake_retriever)
    report = asyncio.run(evaluator.evaluate("tests/fixtures/rag_eval_dataset.jsonl", top_k=5))
    assert "metrics" in report
    assert report["metrics"]["recall_at_1"] == 1.0


def test_evaluator_can_force_skip_rewrite():
    import asyncio

    class _FakeRAGService:
        def __init__(self):
            self.calls = []

        async def retrieve(self, **kwargs):
            self.calls.append(kwargs)
            return RetrievalResult(
                original_query=kwargs["query"],
                rewritten_query=kwargs["query"],
                context="番茄 鸡蛋 翻炒",
                documents=[],
                sources=[
                    {
                        "doc_id": "doc-1",
                        "chunk_type": "steps",
                        "source_scope": "global",
                    }
                ],
                diagnostics={"reranker": {"enabled": False, "called": False}, "retrieval_traces": []},
            )

    service = _FakeRAGService()
    evaluator = OfflineRAGEvaluator(service)
    config = RetrievalConfigOverride(config_name="test", skip_rewrite=True)
    report = asyncio.run(
        evaluator.evaluate(
            "tests/fixtures/rag_eval_dataset.jsonl",
            top_k=5,
            config=config,
            skip_rewrite=True,
        )
    )

    assert service.calls
    assert service.calls[0]["skip_rewrite"] is True
    assert report["retrieval_config"]["skip_rewrite"] is True


def test_evaluator_can_disable_cache_and_set_namespace():
    import asyncio

    class _FakeRAGService:
        def __init__(self):
            self.calls = []

        async def retrieve(self, **kwargs):
            self.calls.append(kwargs)
            return RetrievalResult(
                original_query=kwargs["query"],
                rewritten_query=kwargs["query"],
                context="番茄 鸡蛋 翻炒",
                documents=[],
                sources=[
                    {
                        "doc_id": "doc-1",
                        "parent_id": "doc-1",
                        "dish_name": "番茄炒蛋",
                        "chunk_type": "steps",
                        "source_scope": "global",
                    }
                ],
                diagnostics={"reranker": {"enabled": False, "called": False}, "retrieval_traces": []},
            )

    service = _FakeRAGService()
    evaluator = OfflineRAGEvaluator(service)
    config = RetrievalConfigOverride(
        config_name="dense_only",
        skip_rewrite=True,
        disable_cache=True,
        cache_namespace="dense_only",
    )
    report = asyncio.run(
        evaluator.evaluate(
            "tests/fixtures/rag_eval_dataset.jsonl",
            top_k=5,
            config=config,
            skip_rewrite=True,
            disable_cache=True,
            cache_namespace="dense_only",
        )
    )

    assert service.calls
    assert service.calls[0]["disable_cache"] is True
    assert service.calls[0]["cache_namespace"] == "dense_only"
    assert report["retrieval_config"]["disable_cache"] is True
    assert report["retrieval_config"]["cache_namespace"] == "dense_only"


def test_evaluator_can_skip_metadata_filter():
    import asyncio

    class _FakeRAGService:
        def __init__(self):
            self.calls = []

        async def retrieve(self, **kwargs):
            self.calls.append(kwargs)
            return RetrievalResult(
                original_query=kwargs["query"],
                rewritten_query=kwargs["query"],
                context="鐣寗 楦¤泲 缈荤倰",
                documents=[],
                sources=[
                    {
                        "doc_id": "doc-1",
                        "parent_id": "doc-1",
                        "dish_name": "鐣寗鐐掕泲",
                        "chunk_type": "steps",
                        "source_scope": "global",
                    }
                ],
                diagnostics={"reranker": {"enabled": False, "called": False}, "retrieval_traces": []},
            )

    service = _FakeRAGService()
    evaluator = OfflineRAGEvaluator(service)
    config = RetrievalConfigOverride(
        config_name="dense_only",
        skip_rewrite=True,
        skip_metadata_filter=True,
    )
    report = asyncio.run(
        evaluator.evaluate(
            "tests/fixtures/rag_eval_dataset.jsonl",
            top_k=5,
            config=config,
            skip_rewrite=True,
            skip_metadata_filter=True,
        )
    )

    assert service.calls
    assert service.calls[0]["skip_metadata_filter"] is True
    assert report["retrieval_config"]["skip_metadata_filter"] is True


def test_evaluator_reports_metrics_by_task_type():
    import asyncio

    class _FakeRAGService:
        async def retrieve(self, **kwargs):
            return RetrievalResult(
                original_query=kwargs["query"],
                rewritten_query=kwargs["query"],
                context="番茄 鸡蛋 翻炒",
                documents=[],
                sources=[
                    {
                        "doc_id": "doc-1",
                        "parent_id": "doc-1",
                        "dish_name": "番茄炒蛋",
                        "chunk_type": "steps",
                        "source_scope": "global",
                        "metadata": {"ranker_type": "weighted", "ranker_weights": [0.4, 0.6]},
                    }
                ],
                diagnostics={
                    "retrieval_traces": [{"source_name": "recipes", "ranker_type": "weighted"}],
                    "reranker": {"enabled": True, "called": True, "reranked_count": 1, "model": "test-model"},
                },
            )

    report = asyncio.run(
        OfflineRAGEvaluator(_FakeRAGService()).evaluate(
            "tests/fixtures/rag_eval_dataset.jsonl",
            top_k=5,
            config=RetrievalConfigOverride(config_name="test", skip_rewrite=True),
        )
    )

    assert "metrics_by_task_type" in report
    assert report["metrics_by_task_type"]


def test_evaluator_reports_reranker_preflight_diagnostics():
    import asyncio

    class _FakeRAGService:
        async def retrieve(self, **kwargs):
            return RetrievalResult(
                original_query=kwargs["query"],
                rewritten_query=kwargs["query"],
                context="鐣寗 楦¤泲 缈荤倰",
                documents=[],
                sources=[
                    {
                        "doc_id": "doc-1",
                        "parent_id": "doc-1",
                        "dish_name": "鐣寗鐐掕泲",
                        "chunk_type": "steps",
                        "source_scope": "global",
                    }
                ],
                diagnostics={
                    "retrieval_traces": [],
                    "reranker": {
                        "enabled": True,
                        "called": True,
                        "reranked_count": 0,
                        "model": "Qwen/Qwen3-Reranker-8B",
                        "provider": "siliconflow",
                        "base_url": "https://api.siliconflow.cn/v1/rerank",
                        "api_key_present": True,
                        "api_key_prefix": "sk-test-",
                        "available": False,
                        "preflight_error": "reranker_api_key_suspect",
                        "error": "reranker_api_key_suspect",
                    },
                },
            )

    report = asyncio.run(
        OfflineRAGEvaluator(_FakeRAGService()).evaluate(
            "tests/fixtures/rag_eval_dataset.jsonl",
            top_k=5,
            config=RetrievalConfigOverride(config_name="test", skip_rewrite=True, use_reranker=True),
        )
    )

    assert report["rerank_diagnostics"]["enabled"] is True
    assert report["rerank_diagnostics"]["reranker_called"] is True
    assert report["rerank_diagnostics"]["provider"] == "siliconflow"
    assert report["rerank_diagnostics"]["api_key_present"] is True
    assert report["rerank_diagnostics"]["preflight_error"] == "reranker_api_key_suspect"
