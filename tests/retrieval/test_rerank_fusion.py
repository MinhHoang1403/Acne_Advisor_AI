from __future__ import annotations

from src.retrieval.contracts import RetrievedCandidate
from src.retrieval.rrf import fuse_rerank_with_retrieval_rank


def _candidate(cid: str, rank: int, rerank_rank: int | None) -> RetrievedCandidate:
    return RetrievedCandidate(
        candidate_id=cid, collection="c", text=cid, rank=rank, rerank_rank=rerank_rank
    )


def test_first_stage_leader_is_not_buried_by_cross_encoder() -> None:
    # "gold" đứng đầu tầng truy hồi nhưng Cross-Encoder xếp thứ 10 trên 10.
    candidates = [_candidate(f"c{i}", rank=i + 1, rerank_rank=i) for i in range(1, 10)]
    candidates.insert(0, _candidate("gold", rank=1, rerank_rank=10))
    for i, c in enumerate(candidates[1:], start=2):
        candidates[i - 1] = c.model_copy(update={"rank": i})
    reranked = sorted(candidates, key=lambda c: c.rerank_rank or 0)

    fused = fuse_rerank_with_retrieval_rank(reranked)

    assert [c.candidate_id for c in fused].index("gold") < 9
    assert {c.candidate_id for c in fused} == {c.candidate_id for c in reranked}
    assert next(c for c in fused if c.candidate_id == "gold").rerank_rank == 10


def test_agreeing_rankings_keep_order() -> None:
    candidates = [_candidate(f"c{i}", rank=i, rerank_rank=i) for i in range(1, 6)]

    assert fuse_rerank_with_retrieval_rank(candidates) == candidates


def test_without_rerank_ranks_order_is_preserved() -> None:
    candidates = [_candidate("b", rank=2, rerank_rank=None), _candidate("a", rank=1, rerank_rank=None)]

    assert fuse_rerank_with_retrieval_rank(candidates) == candidates
