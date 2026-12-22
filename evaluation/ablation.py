"""Ablation tầng truy xuất: ba cấu hình lồng nhau, chấm tất định theo đoạn chuẩn.

Đo trực tiếp ``EvidenceRetriever.retrieve()`` trên các ca trả lời, không gọi LLM sinh hay Judge.
Truy vấn đầu vào là câu truy vấn song ngữ mà agent thật đã dùng ở lượt truy hồi đầu tiên
(lấy từ bước collect); nếu chưa có thì dùng câu hỏi độc lập của ca.

Độ đo: Recall@K (Manning, Raghavan & Schütze, 2008, ch. 8), MRR (Voorhees, 1999),
NDCG (Järvelin & Kekäläinen, 2002), kèm CI95 bootstrap và thời gian trung vị mỗi truy vấn.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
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
        "description": "Dense + BM25 → RRF → BGE reranker → RRF hạng rerank + hạng truy hồi → đóng gói (không Graph)",
        "graph_enabled": False,
        "reranker_enabled": True,
    },
    "full": {
        "description": "Cấu hình sản phẩm: Dense + BM25 → RRF, Neo4j Graph thêm ứng viên → BGE reranker → RRF hạng rerank + hạng truy hồi → đóng gói",
        "graph_enabled": True,
        "reranker_enabled": True,
    },
}
IR_METRICS = ("recall_at_3", "recall_at_5", "recall_packed", "mrr", "ndcg_packed")
CONTEXT_MAX_ITEMS = 9
# Embedding của Gemini không tất định: cùng một câu, hai lần gọi có thể lệch (đo được cosine
# 0,998), đủ làm đổi thứ tự kênh dense và làm ablation dao động giữa các lần chạy. Vì vậy
# vector truy vấn được lưu lại và dùng lại, để mọi lần đo so sánh trên cùng đầu vào.
# Tệp nằm trong data/cache/ (không đưa lên Git); xóa tệp là đo lại với embedding mới.
QUERY_EMBEDDING_CACHE_PATH = Path(__file__).resolve().parents[1] / "data" / "cache" / "ablation_query_embeddings.json"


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


def ablation_queries(cases: list[EvaluationCase], records: list[dict[str, Any]] | None) -> dict[str, str]:
    by_case = {r["case_id"]: r.get("acquisition_query") for r in records or []}
    return {case.case_id: by_case.get(case.case_id) or case.judge_question for case in cases}


def _load_stored_embeddings(path: Path, model: str, dims: int) -> dict[str, list[float]]:
    if not path.exists():
        return {}
    stored = json.loads(path.read_text(encoding="utf-8"))
    if stored.get("model") != model or stored.get("dimensions") != dims:
        raise ValueError(
            f"{path.name} được tạo với {stored.get('model')}/{stored.get('dimensions')}, "
            f"khác cấu hình hiện tại {model}/{dims}: xóa tệp để đo lại."
        )
    return stored["vectors"]


def _file_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def prewarm_embeddings(
    queries: list[str],
    batch_size: int = 40,
    stored_path: Path | None = QUERY_EMBEDDING_CACHE_PATH,
) -> int:
    """Nạp vector truy vấn vào cache của tiến trình; mọi cấu hình dùng chung vector.

    Vector đã lưu ở ``stored_path`` được dùng lại; chỉ truy vấn chưa có mới gọi Gemini, rồi
    được ghi thêm vào tệp. Trả về số lượt gọi embedding.
    """

    import src.database.vector_store as vector_store
    from src.ingestion.embedding import active_query_embedding_text
    from src.integrations.google_genai import embed_texts_sync

    model = os.getenv("EMBEDDING_MODEL", vector_store.EMBEDDING_MODEL)
    dims = vector_store.EMBEDDING_DIMENSIONS
    stored = _load_stored_embeddings(stored_path, model, dims) if stored_path else {}
    pending = []
    for query in dict.fromkeys(" ".join(q.split()) for q in queries):
        key = (model, dims, active_query_embedding_text(query))
        if key[2] in stored:
            with vector_store._QUERY_EMBEDDING_CACHE_LOCK:
                vector_store._QUERY_EMBEDDING_CACHE[key] = list(stored[key[2]])
        elif key not in vector_store._QUERY_EMBEDDING_CACHE:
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
                stored[key[2]] = [float(value) for value in vector]
    if stored_path and calls:
        stored_path.parent.mkdir(parents=True, exist_ok=True)
        stored_path.write_text(
            json.dumps({"model": model, "dimensions": dims, "vectors": stored}, ensure_ascii=False),
            encoding="utf-8",
        )
    return calls


async def run_config(name: str, cases: list[EvaluationCase], queries: dict[str, str], verbose: bool) -> dict[str, Any]:
    from src.retrieval.service import EvidenceRetriever

    config = ABLATION_CONFIGS[name]
    retriever = EvidenceRetriever(
        graph_enabled=config["graph_enabled"], reranker_enabled=config["reranker_enabled"]
    )
    rows: list[dict[str, Any]] = []
    try:
        for case in cases:
            started = time.perf_counter()
            result = await retriever.retrieve(query=queries[case.case_id], top_k=CONTEXT_MAX_ITEMS)
            latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
            ranked = []
            for item in (result.metadata.get("packed_context") or {}).get("items") or []:
                payload = item.get("payload") if isinstance(item.get("payload"), dict) else item
                if payload.get("chunk_id") or item.get("item_id"):
                    ranked.append(str(payload.get("chunk_id") or item.get("item_id")))
            rows.append(
                {
                    "case_id": case.case_id,
                    "query": queries[case.case_id],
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
        "latency_ms": {
            "mean": round(statistics.fmean(latencies), 1) if latencies else None,
            "p50": percentile(latencies, 0.5),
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
    config_names: list[str] | None = None,
) -> dict[str, Any]:
    from src.retrieval.service import warm_graph_channel, warm_process_reranker

    answer_cases = [c for c in cases if c.expected_behavior == "answer"]
    queries = ablation_queries(answer_cases, records)
    agent_queries = {r["case_id"] for r in records or [] if r.get("acquisition_query")}
    embed_calls = prewarm_embeddings(list(queries.values()))
    await warm_process_reranker()
    await warm_graph_channel()
    names = config_names or list(ABLATION_CONFIGS)
    unknown = set(names) - set(ABLATION_CONFIGS)
    if unknown:
        raise ValueError(f"Cấu hình ablation không hợp lệ: {sorted(unknown)}")
    configs = [await run_config(name, answer_cases, queries, verbose) for name in names]
    return {
        "answer_cases": len(answer_cases),
        "query_source": "agent_acquisition_query" if records else "standalone_question",
        # Ca agent không truy hồi (từ chối ngay) quay về câu hỏi độc lập của bộ ca.
        "agent_query_cases": sum(c.case_id in agent_queries for c in answer_cases),
        "embedding_batch_calls": embed_calls,
        # Mã băm tệp vector truy vấn đã dùng: hai lần đo chỉ so được với nhau khi trùng mã này.
        "query_embeddings_sha256": _file_sha256(QUERY_EMBEDDING_CACHE_PATH),
        "configs": configs,
    }
