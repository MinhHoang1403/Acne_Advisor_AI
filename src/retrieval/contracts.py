"""Typed contracts nối query, retrieval candidates và packed context.

``score`` giữ raw channel score, ``fused_score``/``rank`` giữ RRF output và
``rerank_score``/``rerank_rank`` giữ local cross-encoder ordering. Các field này
có semantics khác nhau và không được dùng thay thế lẫn nhau.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


# Giá trị mặc định của bước lọc đuôi sau rerank (``RETRIEVAL_RERANK_MIN_SCORE`` và
# ``RETRIEVAL_RERANK_RELATIVE_RATIO``). Retriever và pipeline fingerprint cùng đọc
# hai hằng số này để cache identity luôn phản ánh đúng ngưỡng đang chạy.
RERANK_PRUNE_MIN_SCORE_DEFAULT = 0.18
RERANK_PRUNE_RELATIVE_RATIO_DEFAULT = 0.22

# Ngân sách ký tự mặc định của context packer, dùng chung cho runtime, fingerprint và
# ablation. Nghiên cứu packing nội bộ chọn 7000; giá trị 10000 đang được đo lại bằng
# cấu hình ablation ``full_context_7000``.
RETRIEVAL_CONTEXT_MAX_CHARS_DEFAULT = 10000


def retrieval_architecture_name(*, graph_enabled: bool, reranker_enabled: bool) -> str:
    """Tên kiến trúc truy xuất dùng chung cho retrieval trace, fingerprint và API.

    Trước đây fingerprint luôn ghi kiến trúc 2 kênh dù kênh Neo4j đang bật, khiến
    metadata trả về cho client và báo cáo mô tả sai pipeline thực tế.
    """

    if graph_enabled:
        base = "tri_channel_hybrid_graphrag"
    else:
        base = "dense_bm25_rrf"
    return f"{base}_local_reranker" if reranker_enabled else base


# Các model là data contracts; thuật toán normalize/fuse/pack thuộc module owner.
class NormalizedQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    original_query: str
    normalized_text: str


class CanonicalQueryIdentity(BaseModel):
    """Executed query identities for one bounded retrieval attempt.

    ``overall_rerank_query`` is a compatibility field name. Its value is the
    effective attempt-scoped rerank query, including the targeted query on retry.
    """

    model_config = ConfigDict(extra="forbid")

    current_question: str
    acquisition_query: str
    overall_rerank_query: str


class RetrievedCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    collection: str
    text: str
    score: float | None = None
    fused_score: float | None = None
    rerank_score: float | None = None
    rerank_rank: int | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    matched_metadata: dict[str, Any] = Field(default_factory=dict)
    rank: int | None = None
    debug: dict[str, Any] = Field(default_factory=dict)


class ContextItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_id: str
    role: str
    text: str
    payload: dict[str, Any] = Field(default_factory=dict)
    score: float | None = None
    fused_score: float | None = None
    rerank_score: float | None = None
    rerank_rank: int | None = None
    rank: int | None = None
    matched_metadata: dict[str, Any] = Field(default_factory=dict)
    reason: str


class PackedContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    original_query: str
    items: list[ContextItem] = Field(default_factory=list)
    context_text: str
    chunk_items_count: int = 0
    warnings: list[str] = Field(default_factory=list)
    debug: dict[str, Any] = Field(default_factory=dict)


__all__ = [
    "CanonicalQueryIdentity",
    "ContextItem",
    "NormalizedQuery",
    "PackedContext",
    "RERANK_PRUNE_MIN_SCORE_DEFAULT",
    "RERANK_PRUNE_RELATIVE_RATIO_DEFAULT",
    "RETRIEVAL_CONTEXT_MAX_CHARS_DEFAULT",
    "RetrievedCandidate",
    "retrieval_architecture_name",
]
