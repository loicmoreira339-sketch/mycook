import app.config.config_loader as config_loader


def test_load_rag_config_uses_bailian_provider_specific_env(monkeypatch):
    monkeypatch.setattr(
        config_loader,
        "_load_config_data",
        lambda: {
            "reranker": {
                "enabled": True,
                "type": "bailian",
                "model_name": "gte-rerank-v2",
                "base_url": "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
            }
        },
    )
    monkeypatch.delenv("RERANKER_API_KEY", raising=False)
    monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)
    monkeypatch.setenv("BAILIAN_API_KEY", "sk-bailian-test")

    config = config_loader.load_rag_config()

    assert config.reranker.type == "bailian"
    assert config.reranker.api_key == "sk-bailian-test"


def test_load_rag_config_prefers_generic_reranker_api_key(monkeypatch):
    monkeypatch.setattr(
        config_loader,
        "_load_config_data",
        lambda: {
            "reranker": {
                "enabled": True,
                "type": "bailian",
                "model_name": "gte-rerank-v2",
                "base_url": "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
            }
        },
    )
    monkeypatch.setenv("RERANKER_API_KEY", "sk-generic-test")
    monkeypatch.setenv("BAILIAN_API_KEY", "sk-bailian-test")

    config = config_loader.load_rag_config()

    assert config.reranker.api_key == "sk-generic-test"
