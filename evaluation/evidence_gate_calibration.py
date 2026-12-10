"""Hiệu chỉnh ngưỡng cổng bằng chứng (``src/agent/evidence_gate.py``) bằng đường truy hồi thật.

Với mỗi ca, gọi đúng hàm ``retrieve_evidence`` mà Agent dùng ở lần truy hồi đầu (Dense + BM25 +
Graph, RRF, reranker BGE, đóng gói, bổ sung thành phần biệt dược) rồi đọc ``rerank_score`` của
các đoạn đã đóng gói. Không gọi mô hình sinh; chỉ gọi Gemini embedding cho truy vấn chưa có
vector lưu sẵn.

Nhóm đo:
- ``answer``: ca phải trả lời (bộ chính thức dùng truy vấn thật của agent từ ``system_records``,
  bộ dev dùng câu hỏi gốc);
- ``refuse``: ca đúng miền nhưng kho không có bằng chứng (``insufficient_evidence``);
- ``partial``: ca chỉ có một phần bằng chứng (``partial_evidence``).

Quy tắc chọn ngưỡng (bảo thủ): τ = 2 × điểm cao nhất của nhóm ``refuse``, làm tròn lên 0,01, và
không ca ``refuse`` nào được qua cổng. Bỏ lỡ cơ hội tăng tốc thì chấp nhận được; để lọt một ca
phải từ chối thì không.

    python -m evaluation.evidence_gate_calibration
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
from typing import Any

from evaluation.ablation import QUERY_EMBEDDING_CACHE_PATH, ablation_queries, prewarm_embeddings
from evaluation.common import DATASET_PATH, load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = Path(__file__).resolve().parent / "calibration" / "evidence_gate.json"
# Vector của các truy vấn chỉ dùng cho phép đo này; tách khỏi cache của ablation để không đổi
# dấu vân tay ``query_embeddings_sha256`` mà các số đo truy hồi gốc đã ghi.
GATE_EMBEDDING_CACHE_PATH = PROJECT_ROOT / "data" / "cache" / "evidence_gate_query_embeddings.json"
SAFETY_MULTIPLIER = 2.0


def _group(case: Any) -> str | None:
    if case.expected_behavior == "answer":
        return "answer"
    if case.expected_abstention == "insufficient_evidence":
        return "refuse"
    if case.expected_abstention == "partial_evidence":
        return "partial"
    return None


async def _measure(label: str, cases: list[Any], queries: dict[str, str]) -> list[dict[str, Any]]:
    from src.agent.evidence_gate import evaluate_evidence_gate
    from src.retrieval.service import retrieve_evidence

    rows = []
    for case in cases:
        query = queries[case.case_id]
        payload = await retrieve_evidence.ainvoke(
            {"query": query, "top_k": 9, "rerank_query": query, "retrieval_attempt": 1}
        )
        packed = (payload.get("metadata") or {}).get("packed_context") or {}
        # Ngưỡng 0 để chỉ đo điểm và độ phủ thực thể, không áp ngưỡng nào.
        gate = evaluate_evidence_gate(case.judge_question, packed, threshold=0.0)
        rows.append(
            {
                "dataset": label,
                "case_id": case.case_id,
                "group": _group(case),
                "query_source": "agent_acquisition_query" if query != case.judge_question else "question",
                "max_rerank_score": gate["max_rerank_score"],
                "scores_available": gate["reason"] != "reranker_scores_unavailable",
                "missing_entities": gate["missing_entities"],
            }
        )
    return rows


def _pass_rate(rows: list[dict[str, Any]], tau: float) -> dict[str, Any]:
    passed = [
        r for r in rows
        if r["scores_available"] and (r["max_rerank_score"] or 0.0) >= tau and not r["missing_entities"]
    ]
    return {"passed": len(passed), "total": len(rows), "rate": round(len(passed) / len(rows), 4) if rows else None}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    refuse = [r for r in rows if r["group"] == "refuse"]
    answer = [r for r in rows if r["group"] == "answer"]
    partial = [r for r in rows if r["group"] == "partial"]
    refuse_max = max((r["max_rerank_score"] or 0.0) for r in refuse)
    tau = math.ceil(SAFETY_MULTIPLIER * refuse_max * 100) / 100
    sweep = {
        f"{value:.2f}": {
            "answer_official": _pass_rate([r for r in answer if r["dataset"] == "official"], value),
            "answer_dev": _pass_rate([r for r in answer if r["dataset"] == "dev"], value),
            "refuse": _pass_rate(refuse, value),
            "partial": _pass_rate(partial, value),
        }
        for value in sorted({0.3, 0.4, 0.5, 0.6, 0.7, tau})
    }
    return {
        "rule": "tau = ceil(2 x max refusal score, 0.01); no refusal case may pass",
        "refuse_cases": len(refuse),
        "refuse_scores": sorted(r["max_rerank_score"] or 0.0 for r in refuse),
        "partial_scores": sorted(r["max_rerank_score"] or 0.0 for r in partial),
        "selected_tau": tau,
        "refusals_passing_at_tau": _pass_rate(refuse, tau)["passed"],
        "sweep": sweep,
    }


def _load_stored_vectors(path: Path) -> None:
    """Đưa vector đã lưu vào cache embedding của tiến trình mà không gọi API, không ghi tệp."""

    import os

    import src.database.vector_store as vector_store
    from evaluation.ablation import _load_stored_embeddings

    model = os.getenv("EMBEDDING_MODEL", vector_store.EMBEDDING_MODEL)
    dims = vector_store.EMBEDDING_DIMENSIONS
    stored = _load_stored_embeddings(path, model, dims)
    with vector_store._QUERY_EMBEDDING_CACHE_LOCK:
        for text, vector in stored.items():
            vector_store._QUERY_EMBEDDING_CACHE[(model, dims, text)] = list(vector)


async def run(results_records: Path) -> dict[str, Any]:
    _, official = load_dataset(DATASET_PATH)
    _, dev = load_dataset(DATASET_PATH.parent / "dev_dataset.json")
    official = [c for c in official if _group(c)]
    dev = [c for c in dev if _group(c)]
    records = json.loads(results_records.read_text(encoding="utf-8"))
    records = records if isinstance(records, list) else records.get("records", [])
    official_queries = ablation_queries(official, records)
    dev_queries = ablation_queries(dev, None)
    all_queries = [*official_queries.values(), *dev_queries.values()]
    # Nạp vector có sẵn của ablation (chỉ đọc), rồi chỉ embed phần còn thiếu vào tệp riêng.
    _load_stored_vectors(QUERY_EMBEDDING_CACHE_PATH)
    embed_calls = prewarm_embeddings(all_queries, stored_path=GATE_EMBEDDING_CACHE_PATH)
    rows = [
        *await _measure("official", official, official_queries),
        *await _measure("dev", dev, dev_queries),
    ]
    return {"embedding_batch_calls": embed_calls, "summary": summarize(rows), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--records", type=Path, default=DATASET_PATH.parent / "results" / "system_records.json")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    result = asyncio.run(run(args.records))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
