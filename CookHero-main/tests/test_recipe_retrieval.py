from langchain_core.documents import Document

from app.rag.pipeline.recipe_query_classifier import RecipeQueryClassifier
from app.services.rag_service import RAGService


def _make_doc(chunk_type: str, source_scope: str = "global", score: float = 0.5, user_id: str = "GLOBAL"):
    return Document(
        id=f"{chunk_type}-{source_scope}",
        page_content=f"{chunk_type} content",
        metadata={
            "chunk_id": f"{chunk_type}-{source_scope}",
            "doc_id": f"doc-{chunk_type}-{source_scope}",
            "parent_id": f"doc-{chunk_type}-{source_scope}",
            "chunk_type": chunk_type,
            "source_scope": source_scope,
            "source_type": "personal" if source_scope == "personal" else "howtocook",
            "dish_name": "番茄炒蛋",
            "source": "test.md",
            "retrieval_score": score,
            "user_id": user_id,
        },
    )


def test_query_classifier_routes_step_and_ingredient_queries():
    classifier = RecipeQueryClassifier()
    assert classifier.classify("番茄炒蛋怎么做").preferred_chunk_types[0] == "steps"
    assert classifier.classify("番茄炒蛋需要什么食材").preferred_chunk_types[0] == "ingredients"


def test_rag_service_scores_personal_and_preferred_chunk_types_higher():
    service = object.__new__(RAGService)
    docs = [_make_doc("summary", "global", 0.7), _make_doc("steps", "personal", 0.7, "u1")]
    ranked = RAGService._apply_result_scoring(service, docs, RecipeQueryClassifier().classify("我的番茄炒蛋怎么做"))
    assert ranked[0].metadata["source_scope"] == "personal"
    assert ranked[0].metadata["chunk_type"] == "steps"


def test_extract_sources_contains_structured_fields():
    service = object.__new__(RAGService)
    sources = RAGService._extract_sources(service, [_make_doc("ingredients", "personal", 0.9, "u1")])
    source = sources[0]
    assert source["doc_id"]
    assert source["chunk_id"]
    assert source["chunk_type"] == "ingredients"
    assert source["source_scope"] == "personal"
