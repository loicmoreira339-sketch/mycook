from app.rag.evaluation.metrics import ndcg_at_k


def test_ndcg_at_k_is_one_for_first_hit():
    sample = {"expected_doc_ids": ["doc-1"], "expected_parent_ids": [], "expected_dish_names": []}
    sources = [{"doc_id": "doc-1"}]
    assert ndcg_at_k(sample, sources, 5) == 1.0


def test_ndcg_at_k_is_between_zero_and_one_for_third_hit():
    sample = {"expected_doc_ids": ["doc-1"], "expected_parent_ids": [], "expected_dish_names": []}
    sources = [{"doc_id": "x"}, {"doc_id": "y"}, {"doc_id": "doc-1"}]
    score = ndcg_at_k(sample, sources, 5)
    assert 0.0 < score < 1.0


def test_ndcg_at_k_is_zero_for_miss():
    sample = {"expected_doc_ids": ["doc-1"], "expected_parent_ids": [], "expected_dish_names": []}
    sources = [{"doc_id": "x"}, {"doc_id": "y"}]
    assert ndcg_at_k(sample, sources, 5) == 0.0


def test_ndcg_at_k_multiple_relevant_items_is_bounded():
    sample = {
        "expected_doc_ids": ["doc-1", "doc-2"],
        "expected_parent_ids": [],
        "expected_dish_names": [],
    }
    sources = [{"doc_id": "doc-1"}, {"doc_id": "doc-2"}, {"doc_id": "x"}]
    score = ndcg_at_k(sample, sources, 5)
    assert 0.0 <= score <= 1.0


def test_ndcg_at_k_clamps_duplicate_hits_to_one():
    sample = {"expected_doc_ids": ["doc-1"], "expected_parent_ids": [], "expected_dish_names": []}
    sources = [{"doc_id": "doc-1"}, {"doc_id": "doc-1"}, {"doc_id": "doc-1"}]
    assert ndcg_at_k(sample, sources, 5) == 1.0
