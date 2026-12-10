"""Thí nghiệm D1: cắt đoạn có điểm reranker thấp khỏi ngữ cảnh đã đóng gói.

Chạy cấu hình sản phẩm (``full``: Dense + BM25 + Graph → reranker → đóng gói) đúng một lần cho
mỗi bộ ca, rồi với mỗi ngưỡng τ bỏ các đoạn đã đóng gói có ``rerank_score < τ`` (luôn giữ đoạn
đầu để ngữ cảnh không rỗng). Ghi Recall@Pack, NDCG@Pack và số ký tự đóng gói trung bình. Không
gọi mô hình sinh; truy vấn dùng vector lưu sẵn của ablation.

Tiêu chí áp dụng (``docs/ENHANCEMENT.md`` D1): Recall@Pack của **cả** ``official`` và ``dev``
không giảm, đồng thời số ký tự giảm ≥ 20%.

    python -m evaluation.context_pruning_ablation
"""

from __future__ import annotations

import asyncio
import json
import statistics
from pathlib import Path
from typing import Any

from evaluation.ablation import CONTEXT_MAX_ITEMS, ablation_queries, ir_metrics, prewarm_embeddings
from evaluation.common import DATASET_PATH, describe, load_dataset

THRESHOLDS = (0.01, 0.02, 0.05, 0.1)
MIN_CHAR_REDUCTION = 0.20
OUTPUT_PATH = Path(__file__).resolve().parent / "results" / "context_pruning_ablation.json"


def prune(items: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    """Bỏ đoạn có điểm dưới ngưỡng, giữ nguyên thứ tự đóng gói và luôn giữ đoạn đầu."""

    return [item for index, item in enumerate(items) if index == 0 or item["rerank_score"] >= threshold]


async def _packed_items(cases: list[Any], queries: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    from src.retrieval.service import EvidenceRetriever

    retriever = EvidenceRetriever(graph_enabled=True, reranker_enabled=True)
    packed: dict[str, list[dict[str, Any]]] = {}
    try:
        for case in cases:
            result = await retriever.retrieve(query=queries[case.case_id], top_k=CONTEXT_MAX_ITEMS)
            items = (result.metadata.get("packed_context") or {}).get("items") or []
            if any(item.get("rerank_score") is None for item in items):
                raise RuntimeError(f"{case.case_id}: reranker không trả điểm, không đo được D1")
            packed[case.case_id] = [
                {
                    "chunk_id": str(item.get("item_id")),
                    "rerank_score": float(item["rerank_score"]),
                    "chars": len(str(item.get("text") or "")),
                }
                for item in items
            ]
    finally:
        if retriever._graph_store is not None:
            await retriever._graph_store.close()
    return packed


def summarize(cases: list[Any], packed: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    gold = {case.case_id: list(case.reference_context_ids) for case in cases}

    def variant(threshold: float | None) -> dict[str, Any]:
        rows = []
        for case_id, items in packed.items():
            kept = items if threshold is None else prune(items, threshold)
            metrics = ir_metrics([item["chunk_id"] for item in kept], gold[case_id])
            rows.append({"case_id": case_id, "items": len(kept), "chars": sum(i["chars"] for i in kept), **metrics})
        return {
            "recall_packed": describe([r["recall_packed"] for r in rows])["mean"],
            "ndcg_packed": describe([r["ndcg_packed"] for r in rows])["mean"],
            "mean_items": round(statistics.fmean(r["items"] for r in rows), 2),
            "mean_chars": round(statistics.fmean(r["chars"] for r in rows), 1),
            "recall_lost_cases": [],
            "rows": rows,
        }

    baseline = variant(None)
    by_case = {r["case_id"]: r["recall_packed"] for r in baseline["rows"]}
    variants = {"no_pruning": baseline}
    for threshold in THRESHOLDS:
        result = variant(threshold)
        result["recall_lost_cases"] = [
            r["case_id"] for r in result["rows"] if r["recall_packed"] < by_case[r["case_id"]]
        ]
        result["char_reduction"] = round(1 - result["mean_chars"] / baseline["mean_chars"], 4)
        variants[f"tau_{threshold}"] = result
    return variants


async def run() -> dict[str, Any]:
    from src.retrieval.service import warm_graph_channel, warm_process_reranker

    _, official = load_dataset(DATASET_PATH)
    _, dev = load_dataset(DATASET_PATH.parent / "dev_dataset.json")
    official = [c for c in official if c.expected_behavior == "answer"]
    dev = [c for c in dev if c.expected_behavior == "answer"]
    raw = json.loads((DATASET_PATH.parent / "results" / "system_records.json").read_text(encoding="utf-8"))
    records = raw if isinstance(raw, list) else raw.get("records", [])
    official_queries = ablation_queries(official, records)
    dev_queries = ablation_queries(dev, None)
    embed_calls = prewarm_embeddings([*official_queries.values(), *dev_queries.values()])
    await warm_process_reranker()
    await warm_graph_channel()
    datasets = {
        "official": summarize(official, await _packed_items(official, official_queries)),
        "dev": summarize(dev, await _packed_items(dev, dev_queries)),
    }
    decision = {}
    for name in [f"tau_{t}" for t in THRESHOLDS]:
        no_recall_loss = all(
            datasets[d][name]["recall_packed"] >= datasets[d]["no_pruning"]["recall_packed"] for d in datasets
        )
        enough_reduction = all(datasets[d][name]["char_reduction"] >= MIN_CHAR_REDUCTION for d in datasets)
        decision[name] = {"no_recall_loss": no_recall_loss, "char_reduction_ok": enough_reduction,
                          "applicable": no_recall_loss and enough_reduction}
    return {"embedding_batch_calls": embed_calls, "thresholds": list(THRESHOLDS),
            "criteria": {"recall_packed": "không giảm ở cả hai bộ", "min_char_reduction": MIN_CHAR_REDUCTION},
            "decision": decision, "datasets": datasets}


def main() -> None:
    result = asyncio.run(run())
    OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for dataset, variants in result["datasets"].items():
        for name, v in variants.items():
            print(f"[D1] {dataset:<8} {name:<11} R@Pack={v['recall_packed']} NDCG={v['ndcg_packed']} "
                  f"đoạn={v['mean_items']} ký tự={v['mean_chars']} giảm={v.get('char_reduction', 0)} "
                  f"mất={v['recall_lost_cases']}")
    print(json.dumps(result["decision"], ensure_ascii=False))


if __name__ == "__main__":
    main()
