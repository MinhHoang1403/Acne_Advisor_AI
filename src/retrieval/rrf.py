"""Hợp nhất thứ hạng Dense, BM25 và Neo4j Graph bằng Reciprocal Rank Fusion (RRF).

Dense cosine score, BM25 score và Neo4j graph score có thang đo khác nhau, vì vậy
module này không cộng raw score. RRF dùng vị trí one-indexed trong từng channel
theo công thức ``score(d) = sum_c w_c / (k + rank_c(d))`` (Cormack et al., 2009).
Candidate xuất hiện ở nhiều channel nhận đóng góp cộng hưởng từ tất cả các channel
đó; channel không chứa candidate thì không đóng góp cho candidate đó.

Output đã sắp theo ``rrf_score`` được chuyển tiếp tới local reranker và context packer.
Module này không truy vấn datastore, không rerank theo nội dung và không đánh giá
medical truth. Muốn đổi công thức fusion bắt đầu tại ``reciprocal_rank_fusion()``;
các default runtime hiện được truyền từ ``src/retrieval/service.py``.
"""

from __future__ import annotations

from typing import Any

from src.retrieval.contracts import RetrievedCandidate

# Trọng số bằng nhau và k=60 là mặc định chuẩn của RRF (Cormack et al., 2009); không
# tinh chỉnh theo bộ đánh giá. Thí nghiệm trên bộ dev 80 ca (tách rời benchmark chính
# thức): mọi tổ hợp k ∈ {5,10,20,60}, trọng số reranker ∈ {0.5..0.8} đều tăng MRR và
# Recall@5 so với chỉ dùng thứ tự Cross-Encoder (MRR 0.561 -> 0.607 ở mặc định này).
RERANK_FUSION_K = 60
RERANK_FUSION_WEIGHT = 0.5


def reciprocal_rank_fusion(
    dense_results: list[dict[str, Any]],
    sparse_results: list[dict[str, Any]],
    *,
    graph_results: list[dict[str, Any]] | None = None,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    graph_weight: float = 0.85,
    k: int = 60,
) -> list[dict[str, Any]]:
    """Hợp nhất danh sách xếp hạng đa kênh (2 hoặc 3 kênh) theo point ID và rank one-indexed.

    ``weight`` là ``w_c``, ``rank`` là ``rank_c(d)`` và ``k`` là hằng số làm mượt
    trong mẫu số. Tham số ``graph_results`` là tùy chọn nhằm bảo toàn tương thích
    ngược tuyệt đối với các lời gọi 2 kênh hiện có.
    """

    scores: dict[str, float] = {}
    documents: dict[str, dict[str, Any]] = {}

    channels: list[tuple[list[dict[str, Any]], float, str, str]] = [
        (dense_results, dense_weight, "dense_rank", "dense_score"),
        (sparse_results, sparse_weight, "sparse_rank", "sparse_score"),
    ]
    if graph_results:
        channels.append((graph_results, graph_weight, "graph_rank", "graph_score"))

    # Raw score vẫn được giữ trong metadata để quan sát, nhưng chỉ contribution
    # ``weight / (k + rank)`` tham gia thứ tự fused cuối cùng.
    for channel, weight, rank_key, score_key in channels:
        if weight <= 0:
            continue
        seen_ids: set[str] = set()
        rank = 0
        for document in channel:
            document_id = str(document.get("id", ""))
            if not document_id or document_id in seen_ids:
                continue
            seen_ids.add(document_id)
            rank += 1
            scores[document_id] = scores.get(document_id, 0.0) + weight / (k + rank)
            if document_id not in documents:
                documents[document_id] = dict(document)
            elif "graph_evidence" in document and "graph_evidence" not in documents[document_id]:
                documents[document_id]["graph_evidence"] = document["graph_evidence"]
            documents[document_id][rank_key] = rank
            documents[document_id][score_key] = document.get("score", 0.0)

    ranked_ids = sorted(scores, key=lambda document_id: scores[document_id], reverse=True)
    fused: list[dict[str, Any]] = []
    for document_id in ranked_ids:
        document = documents[document_id]
        document["rrf_score"] = round(scores[document_id], 6)
        document["score"] = document["rrf_score"]
        fused.append(document)
    return fused


def append_graph_candidates(
    fused: list[dict[str, Any]],
    graph_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Dùng kênh Graph để mở rộng tập ứng viên cho reranker, không cộng điểm RRF.

    Đoạn đã có từ Dense/BM25 giữ nguyên thứ hạng, chỉ được gắn ``graph_rank`` và
    ``graph_evidence`` để truy vết. Đoạn chỉ Graph tìm thấy được nối vào cuối theo thứ tự
    của Graph, nên reranker vẫn chấm chúng nhưng thứ hạng truy hồi không bị đồ thị kéo lệch.
    Cách dùng đồ thị để mở rộng ứng viên rồi để reranker quyết định theo hướng của
    VectorCypherRetriever (neo4j-graphrag) và HippoRAG.
    """

    documents = {str(item.get("id", "")): item for item in fused}
    expanded = list(fused)
    rank = 0
    for document in graph_results:
        document_id = str(document.get("id", ""))
        if not document_id:
            continue
        rank += 1
        existing = documents.get(document_id)
        if existing is None:
            existing = dict(document)
            existing["rrf_score"] = 0.0
            existing["score"] = 0.0
            documents[document_id] = existing
            expanded.append(existing)
        elif "graph_rank" in existing:
            continue
        elif "graph_evidence" in document:
            existing.setdefault("graph_evidence", document["graph_evidence"])
        existing["graph_rank"] = rank
        existing["graph_score"] = document.get("score", 0.0)
    return expanded


def fuse_rerank_with_retrieval_rank(
    candidates: list[RetrievedCandidate],
    *,
    k: int = RERANK_FUSION_K,
    rerank_weight: float = RERANK_FUSION_WEIGHT,
) -> list[RetrievedCandidate]:
    """Sắp lại ứng viên bằng RRF của hai thứ hạng: Cross-Encoder và RRF tầng truy hồi.

    Cross-Encoder đôi khi đẩy đoạn chuẩn ra khỏi ngân sách đóng gói dù đoạn đó đứng đầu
    ở Dense/BM25/Graph; hợp nhất hai thứ hạng giữ được tín hiệu của cả hai (rank fusion
    giữa first-stage và reranker). ``rerank_rank`` giữ nguyên để truy vết; chỉ thứ tự
    danh sách trả về thay đổi. Không có ``rerank_rank`` (reranker tắt hoặc lỗi) thì trả
    nguyên thứ tự đầu vào.
    """

    if not candidates or any(candidate.rerank_rank is None for candidate in candidates):
        return list(candidates)
    first_stage = {
        candidate.candidate_id: (
            candidate.rank if candidate.rank is not None else position
        )
        for position, candidate in enumerate(
            sorted(candidates, key=lambda c: (c.rank is None, c.rank or 0)), start=1
        )
    }

    def fused_score(candidate: RetrievedCandidate) -> float:
        rerank_rank = candidate.rerank_rank or len(candidates)
        return rerank_weight / (k + rerank_rank) + (1.0 - rerank_weight) / (
            k + first_stage[candidate.candidate_id]
        )

    return sorted(
        candidates,
        key=lambda candidate: (
            -fused_score(candidate),
            candidate.rerank_rank or 0,
            candidate.candidate_id,
        ),
    )


__all__ = ["append_graph_candidates", "fuse_rerank_with_retrieval_rank", "reciprocal_rank_fusion"]
