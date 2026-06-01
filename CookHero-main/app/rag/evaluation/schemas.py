from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant", "tool"]
    content: str


class RetrievalEvalSample(BaseModel):
    id: str
    task_type: str = "unknown"
    query: str
    history: List[ConversationTurn] = Field(default_factory=list)
    scope: Literal["global", "personal", "mixed"] = "global"
    user_id: Optional[str] = None
    skip_rewrite: bool = False
    expected_doc_ids: List[str] = Field(default_factory=list)
    expected_parent_ids: List[str] = Field(default_factory=list)
    expected_dish_names: List[str] = Field(default_factory=list)
    expected_chunk_types: List[str] = Field(default_factory=list)
    expected_answer_keywords: List[str] = Field(default_factory=list)
    forbidden_ingredients: List[str] = Field(default_factory=list)
    expected_tool: Optional[str] = None
    expected_tool_query_keywords: List[str] = Field(default_factory=list)
    notes: Optional[str] = None


class RetrievedSource(BaseModel):
    rank: int
    doc_id: Optional[str] = None
    parent_id: Optional[str] = None
    dish_name: Optional[str] = None
    chunk_type: Optional[str] = None
    source_scope: Optional[str] = None
    retrieval_score: Optional[float] = None
    normalized_retrieval_score: Optional[float] = None
    rerank_score: Optional[float] = None
    normalized_rerank_score: Optional[float] = None
    business_boost: Optional[float] = None
    final_score: Optional[float] = None
    changed_rank: Optional[bool] = None
    ranker_type: Optional[str] = None
    ranker_weights: Optional[List[float]] = None
    candidate_sources: List[str] = Field(default_factory=list)
    text_preview: Optional[str] = None
    metadata_missing: List[str] = Field(default_factory=list)


class RetrievalEvalDetail(BaseModel):
    id: str
    task_type: str
    query: str
    expected_doc_ids: List[str] = Field(default_factory=list)
    expected_parent_ids: List[str] = Field(default_factory=list)
    expected_dish_names: List[str] = Field(default_factory=list)
    expected_chunk_types: List[str] = Field(default_factory=list)
    retrieved_sources: List[RetrievedSource] = Field(default_factory=list)
    context_preview: str = ""
    recall_at_1: float = 0.0
    recall_at_3: float = 0.0
    recall_at_5: float = 0.0
    precision_at_5: float = 0.0
    success_at_5: float = 0.0
    mrr: float = 0.0
    ndcg_at_5: float = 0.0
    chunk_type_hit: float = 0.0
    keyword_hit_rate: float = 0.0
    personal_priority_at_1: Optional[float] = None
    constraint_violation: Optional[float] = None
    latency_ms: Optional[float] = None
    retrieval_trace: List[Dict[str, Any]] = Field(default_factory=list)
    reranker_enabled: bool = False
    reranker_model: Optional[str] = None
    reranker_called: bool = False
    reranker_provider: Optional[str] = None
    reranker_base_url: Optional[str] = None
    reranker_api_key_present: Optional[bool] = None
    reranker_api_key_prefix: Optional[str] = None
    reranker_available: Optional[bool] = None
    rerank_preflight_error: Optional[str] = None
    rerank_error: Optional[str] = None
    reranked_count: int = 0
    error: Optional[str] = None


class RetrievalEvalReport(BaseModel):
    metrics: Dict[str, Any]
    per_query: List[Dict[str, Any]]
