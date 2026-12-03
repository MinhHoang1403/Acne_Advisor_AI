"""Ablation tầng truy xuất: ba cấu hình lồng nhau, chấm tất định theo đoạn chuẩn.

Đo trực tiếp ``EvidenceRetriever.retrieve()`` trên các ca trả lời, không gọi LLM sinh hay Judge.
Truy vấn đầu vào là câu truy vấn song ngữ mà agent thật đã dùng ở lượt truy hồi đầu tiên
(lấy từ bước collect); nếu chưa có thì dùng câu hỏi độc lập của ca.

Độ đo: Recall@K (Manning, Raghavan & Schütze, 2008, ch. 8), MRR (Voorhees, 1999),
NDCG (Järvelin & Kekäläinen, 2002), kèm CI95 bootstrap.
"""

from __future__ import annotations

import math
import os
import statistics
import time
from typing import Any

from evaluation.common import EvaluationCase, describe, percentile

# Ba cấu hình lồng nhau: mỗi bước thêm đúng một thành phần so với bước trước.
ABLATION_CONFIGS: dict[str, dict[str, Any]] = {
    "dense_bm25": {
        "description": "Dense + BM25 → RRF → đóng gói (không reranker, không Graph)",
        "graph_enabled": False,
        "reranker_enabled": False,
    },
    "dense_bm25_rerank": {
        "description": "Dense + BM25 → RRF → BGE reranker → đóng gói (không Graph)",
        "graph_enabled": False,
        "reranker_enabled": True,
    },
    "full": {
        "description": "Cấu hình sản phẩm: Dense + BM25 + Neo4j Graph → RRF → BGE reranker → đóng gói",
        "graph_enabled": True,
        "reranker_enabled": True,
    },
}
IR_METRICS = ("recall_at_3", "recall_at_5", "recall_packed", "mrr", "ndcg_packed")
CONTEXT_MAX_ITEMS = 9


def ir_metrics(ranked_ids: list[str], gold_ids: list[str]) -> dict[str, Any]:
    """Recall@3/@5/@Pack, MRR và NDCG@Pack của một ca (nhị phân: đoạn chuẩn = liên quan)."""

    gold = set(gold_ids)
    ranked = list(dict.fromkeys(ranked_ids))
    first_rank = next((i for i, cid in enumerate(ranked, 1) if cid in gold), None)
    dcg = sum(1.0 / math.log2(i + 1) for i, cid in enumerate(ranked, 1) if cid in gold)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, len(gold) + 1))

    def recall(k: int | None) -> float:
        subset = ranked if k is None else ranked[:k]
        return round(len(gold & set(subset)) / len(gold), 4) if gold else 0.0

    return {
        "first_hit_rank": first_rank,
        "recall_at_3": recall(3),
        "recall_at_5": recall(5),
        "recall_packed": recall(None),
        "mrr": round(1.0 / first_rank, 4) if first_rank else 0.0,
        "ndcg_packed": round(dcg / idcg, 4) if idcg else 0.0,
    }


def ablation_queries(
    cases: list[EvaluationCase], records: list[dict[str, Any]] | None
) -> dict[str, tuple[str, str]]:
    """(truy vấn thu thập, truy vấn rerank) của từng ca, đúng như agent đã dùng.

    Ca agent không truy hồi quay về câu hỏi độc lập cho cả hai truy vấn.
    """

    by_case = {r["case_id"]: r for r in records or [] if r.get("acquisition_query")}
    queries = {}
    for case in cases:
        record = by_case.get(case.case_id) or {}
        acquisition = record.get("acquisition_query") or case.judge_question
        queries[case.case_id] = (acquisition, record.get("rerank_query") or acquisition)
    return queries


def prewarm_embeddings(queries: list[str], batch_size: int = 40) -> int:
    """Nhúng theo lô mọi truy vấn vào cache của tiến trình; ba cấu hình dùng chung vector."""

    import src.database.vector_store as vector_store
    from src.ingestion.embedding import active_query_embedding_text
    from src.integrations.google_genai import embed_texts_sync

    model = os.getenv("EMBEDDING_MODEL", vector_store.EMBEDDING_MODEL)
    dims = vector_store.EMBEDDING_DIMENSIONS
    pending = []
    for query in dict.fromkeys(" ".join(q.split()) for q in queries):
        key = (model, dims, active_query_embedding_text(query))
        if key not in vector_store._QUERY_EMBEDDING_CACHE:
            pending.append(key)
    calls = 0
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        vectors = embed_texts_sync(
            [key[2] for key in batch],
            model_name=model,
            task_type=None,
            expected_dimensions=dims,
            output_dimensions=dims,
            request_timeout=45.0,
        )
        calls += 1
        with vector_store._QUERY_EMBEDDING_CACHE_LOCK:
            for key, vector in zip(batch, vectors, strict=True):
                vector_store._QUERY_EMBEDDING_CACHE[key] = list(vector)
    return calls


async def run_config(
    name: str, cases: list[EvaluationCase], queries: dict[str, tuple[str, str]], verbose: bool
) -> dict[str, Any]:
    from src.retrieval.service import EvidenceRetriever

    config = ABLATION_CONFIGS[name]
    retriever = EvidenceRetriever(
        graph_enabled=config["graph_enabled"], reranker_enabled=config["reranker_enabled"]
    )
    rows = []
    try:
        for case in cases:
            started = time.perf_counter()
            acquisition, rerank = queries[case.case_id]
            result = await retriever.retrieve(
                query=acquisition, top_k=CONTEXT_MAX_ITEMS, rerank_query=rerank
            )
            latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
            ranked = []
            for item in (result.metadata.get("packed_context") or {}).get("items") or []:
                payload = item.get("payload") if isinstance(item.get("payload"), dict) else item
                if payload.get("chunk_id") or item.get("item_id"):
                    ranked.append(str(payload.get("chunk_id") or item.get("item_id")))
            rows.append(
                {
                    "case_id": case.case_id,
                    "dialogue_type": case.dialogue_type,
                    "query": acquisition,
                    "retrieved_ids": ranked,
                    "latency_ms": latency_ms,
                    **ir_metrics(ranked, list(case.reference_context_ids)),
                }
            )
    finally:
        if retriever._graph_store is not None:
            await retriever._graph_store.close()

    latencies = [r["latency_ms"] for r in rows]
    summary = {
        "config": name,
        "description": config["description"],
        "cases": len(rows),
        "metrics": {m: describe([r[m] for r in rows]) for m in IR_METRICS},
        "brand_bridge_recall_packed": describe(
            [r["recall_packed"] for r in rows if r["dialogue_type"] == "brand_bridge"]
        )["mean"],
        "latency_ms": {
            "mean": round(statistics.fmean(latencies), 1) if latencies else None,
            "p50": percentile(latencies, 0.5),
            "p95": percentile(latencies, 0.95),
        },
        "rows": rows,
    }
    if verbose:
        m = summary["metrics"]
        print(
            f"[ablation] {name:<18} R@3={m['recall_at_3']['mean']} R@Pack={m['recall_packed']['mean']} "
            f"MRR={m['mrr']['mean']} NDCG={m['ndcg_packed']['mean']} p50={summary['latency_ms']['p50']}ms",
            flush=True,
        )
    return summary


async def run_ablation(
    cases: list[EvaluationCase],
    records: list[dict[str, Any]] | None = None,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    from src.retrieval.service import warm_graph_channel, warm_process_reranker

    answer_cases = [c for c in cases if c.expected_behavior == "answer"]
    queries = ablation_queries(answer_cases, records)
    agent_queries = {r["case_id"] for r in records or [] if r.get("acquisition_query")}
    embed_calls = prewarm_embeddings([acquisition for acquisition, _ in queries.values()])
    await warm_process_reranker()
    await warm_graph_channel()
    configs = [await run_config(name, answer_cases, queries, verbose) for name in ABLATION_CONFIGS]
    return {
        "answer_cases": len(answer_cases),
        "query_source": "agent_acquisition_query" if records else "standalone_question",
        # Ca agent không truy hồi (từ chối ngay) quay về câu hỏi độc lập của bộ ca.
        "agent_query_cases": sum(c.case_id in agent_queries for c in answer_cases),
        "embedding_batch_calls": embed_calls,
        "configs": configs,
    }
