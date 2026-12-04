"""Typed contracts nối query, retrieval candidates và packed context.

``score`` giữ raw channel score, ``fused_score``/``rank`` giữ RRF output và
``rerank_score``/``rerank_rank`` giữ local cross-encoder ordering. Các field này
có semantics khác nhau và không được dùng thay thế lẫn nhau.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


# Ngân sách ký tự mặc định của context packer, dùng chung cho runtime, fingerprint và
# ablation. Quét trên 80 ca trả lời của evaluation/dataset.json (2026-12-03): 10000 ký tự chỉ chứa trung bình 7,1/9
# đoạn và cắt mất đoạn chuẩn ở hạng 5-9 sau rerank (Recall@Pack 0,85); 16000 ký tự
# chứa 8,98/9 đoạn (Recall@Pack 0,90). Ở mức này giới hạn 9 đoạn là ràng buộc thực
# sự, ngân sách ký tự chỉ còn chặn đoạn dài bất thường (đoạn p90 của kho = 2110 ký tự).
RETRIEVAL_CONTEXT_MAX_CHARS_DEFAULT = 16000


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
    "RETRIEVAL_CONTEXT_MAX_CHARS_DEFAULT",
    "RetrievedCandidate",
    "retrieval_architecture_name",
]
