from langchain_core.documents import Document

from app.config.rag_config import RerankerConfig
from app.rag.rerankers.bailian_reranker import BailianReranker
from app.rag.rerankers.siliconflow_reranker import SiliconFlowReranker


def test_siliconflow_reranker_reports_missing_key_preflight():
    reranker = SiliconFlowReranker(
        RerankerConfig(
            enabled=True,
            type="siliconflow",
            model_name="Qwen/Qwen3-Reranker-8B",
            api_key=None,
        )
    )

    diagnostics = reranker.diagnostics()

    assert diagnostics["available"] is False
    assert diagnostics["preflight_error"].startswith("reranker_api_key_missing")


def test_siliconflow_reranker_reports_suspect_key_preflight():
    reranker = SiliconFlowReranker(
        RerankerConfig(
            enabled=True,
            type="siliconflow",
            model_name="Qwen/Qwen3-Reranker-8B",
            api_key="modelscope-token",
        )
    )

    diagnostics = reranker.diagnostics()

    assert diagnostics["available"] is False
    assert diagnostics["preflight_error"].startswith("reranker_api_key_suspect")


def test_siliconflow_reranker_marks_docs_when_preflight_fails():
    reranker = SiliconFlowReranker(
        RerankerConfig(
            enabled=True,
            type="siliconflow",
            model_name="Qwen/Qwen3-Reranker-8B",
            api_key="placeholder-key",
        )
    )
    docs = [Document(page_content="doc-1", metadata={})]

    reranked = __import__("asyncio").run(reranker.rerank("query", docs))

    assert reranked[0].metadata["rerank_score"] is None
    assert reranked[0].metadata["rerank_error"].startswith("reranker_api_key_")


def test_bailian_reranker_reports_missing_key_preflight():
    reranker = BailianReranker(
        RerankerConfig(
            enabled=True,
            type="bailian",
            model_name="gte-rerank-v2",
            base_url="https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
            api_key=None,
        )
    )

    diagnostics = reranker.diagnostics()

    assert diagnostics["provider"] == "bailian"
    assert diagnostics["available"] is False
    assert diagnostics["preflight_error"].startswith("reranker_api_key_missing")


def test_bailian_reranker_marks_docs_when_preflight_fails():
    reranker = BailianReranker(
        RerankerConfig(
            enabled=True,
            type="bailian",
            model_name="gte-rerank-v2",
            base_url="https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
            api_key="placeholder-key",
        )
    )
    docs = [Document(page_content="doc-1", metadata={})]

    reranked = __import__("asyncio").run(reranker.rerank("query", docs))

    assert reranked[0].metadata["rerank_score"] is None
    assert reranked[0].metadata["rerank_error"].startswith("reranker_api_key_")
