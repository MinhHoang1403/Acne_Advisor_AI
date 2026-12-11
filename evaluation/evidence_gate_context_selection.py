"""Đo cách chọn đoạn đưa sang bước sinh khi cổng bằng chứng mở.

Khi cổng mở, Agent bỏ lượt LLM thẩm định lần hai nên cũng mất bước LLM chọn đoạn hỗ trợ
trực tiếp: bước sinh nhận toàn bộ ngữ cảnh đã đóng gói. Script này đo, trên đường truy hồi
thật (giống ``evaluation/evidence_gate_calibration.py``) và chỉ với các ca mà cổng mở, các quy
tắc chọn đoạn tất định theo điểm reranker:

- ``top_N``: N đoạn có điểm cao nhất;
- ``pack_N``: N đoạn đầu theo thứ tự đóng gói (RRF của hạng reranker và hạng truy hồi);
- ``rel_α``: đoạn có điểm ≥ α × điểm cao nhất.

Mọi quy tắc đều bù thêm đoạn (theo điểm giảm dần) tới khi mọi hoạt chất/biệt dược trong câu
hỏi có mặt, giống điều kiện thứ hai của cổng. Ghi ID Recall (đoạn chuẩn còn trong ngữ cảnh),
ID Precision, số đoạn và số ký tự. Không gọi mô hình sinh.

Tiêu chí đặt trước khi đo: không mất đoạn chuẩn nào so với gửi toàn bộ ngữ cảnh, trên cả
``official`` và ``dev``; trong các quy tắc đạt, chọn quy tắc giữ ít đoạn nhất.

    python -m evaluation.evidence_gate_context_selection
"""

from __future__ import annotations

import asyncio
import json
import statistics
from pathlib import Path
from typing import Any

from evaluation.ablation import QUERY_EMBEDDING_CACHE_PATH, ablation_queries, prewarm_embeddings
from evaluation.common import DATASET_PATH, load_dataset
from evaluation.evidence_gate_calibration import GATE_EMBEDDING_CACHE_PATH, _load_stored_vectors

TOP_N = (2, 3, 4, 5)
PACK_N = (3, 4, 5, 6)
RELATIVE = (0.3, 0.5, 0.7)
OUTPUT_PATH = Path(__file__).resolve().parent / "calibration" / "evidence_gate_context_selection.json"


def select_items(question: str, items: list[dict[str, Any]], rule: str) -> list[dict[str, Any]]:
    """Chọn đoạn theo quy tắc, bù đoạn tới khi đủ thực thể của câu hỏi; giữ thứ tự theo điểm."""

    from src.agent.evidence_gate import missing_question_entities

    if rule == "all":
        return list(items)
    kind, value = rule.split("_")
    ranked = list(items) if kind == "pack" else sorted(
        items, key=lambda item: item["rerank_score"], reverse=True
    )
    if kind in {"top", "pack"}:
        chosen = ranked[: int(value)]
    else:
        floor = float(value) * ranked[0]["rerank_score"]
        chosen = [item for item in ranked if item["rerank_score"] >= floor]
    rest = [item for item in ranked if item not in chosen]
    while rest and missing_question_entities(question, "\n\n".join(i["text"] for i in chosen)):
        chosen.append(rest.pop(0))
    return chosen


async def _gated_cases(label: str, cases: list[Any], queries: dict[str, str]) -> list[dict[str, Any]]:
    from src.agent.evidence_gate import evaluate_evidence_gate
    from src.retrieval.service import retrieve_evidence

    rows = []
    for case in cases:
        query = queries[case.case_id]
        payload = await retrieve_evidence.ainvoke(
            {"query": query, "top_k": 9, "rerank_query": query, "retrieval_attempt": 1}
        )
        packed = (payload.get("metadata") or {}).get("packed_context") or {}
        if not evaluate_evidence_gate(case.judge_question, packed)["passed"]:
            continue
        items = [
            {"id": str(item.get("item_id")), "rerank_score": float(item["rerank_score"]),
             "text": str(item.get("text") or "")}
            for item in packed.get("items") or []
        ]
        rows.append({"dataset": label, "case_id": case.case_id, "question": case.judge_question,
                     "gold": list(case.reference_context_ids), "items": items})
    return rows


def _measure(rows: list[dict[str, Any]], rule: str) -> dict[str, Any]:
    per_case = []
    for row in rows:
        kept = select_items(row["question"], row["items"], rule)
        ids = {item["id"] for item in kept}
        gold = set(row["gold"])
        per_case.append({
            "case_id": row["case_id"],
            "recall": len(gold & ids) / len(gold) if gold else 0.0,
            "precision": len(gold & ids) / len(ids) if ids else 0.0,
            "items": len(kept),
            "chars": sum(len(item["text"]) for item in kept),
        })
    mean = lambda key: round(statistics.fmean(r[key] for r in per_case), 4)  # noqa: E731
    return {"cases": len(per_case), "id_recall": mean("recall"), "id_precision": mean("precision"),
            "mean_items": mean("items"), "mean_chars": round(mean("chars"), 1), "per_case": per_case}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rules = [
        "all",
        *[f"top_{n}" for n in TOP_N],
        *[f"pack_{n}" for n in PACK_N],
        *[f"rel_{a}" for a in RELATIVE],
    ]
    result: dict[str, Any] = {"datasets": {}, "decision": {}}
    for label in ("official", "dev"):
        subset = [r for r in rows if r["dataset"] == label]
        result["datasets"][label] = {rule: _measure(subset, rule) for rule in rules}
    for rule in rules[1:]:
        lost = {
            label: [
                case["case_id"]
                for case, base in zip(result["datasets"][label][rule]["per_case"],
                                      result["datasets"][label]["all"]["per_case"], strict=True)
                if case["recall"] < base["recall"]
            ]
            for label in ("official", "dev")
        }
        result["decision"][rule] = {"gold_lost": lost, "passes": not any(lost.values())}
    passing = [r for r in rules[1:] if result["decision"][r]["passes"]]
    result["selected_rule"] = min(
        passing,
        key=lambda r: sum(result["datasets"][d][r]["mean_items"] for d in ("official", "dev")),
        default=None,
    )
    return result


async def run(records_path: Path) -> dict[str, Any]:
    _, official = load_dataset(DATASET_PATH)
    _, dev = load_dataset(DATASET_PATH.parent / "dev_dataset.json")
    official = [c for c in official if c.expected_behavior == "answer"]
    dev = [c for c in dev if c.expected_behavior == "answer"]
    raw = json.loads(records_path.read_text(encoding="utf-8"))
    records = raw if isinstance(raw, list) else raw.get("records", [])
    official_queries = ablation_queries(official, records)
    dev_queries = ablation_queries(dev, None)
    _load_stored_vectors(QUERY_EMBEDDING_CACHE_PATH)
    embed_calls = prewarm_embeddings(
        [*official_queries.values(), *dev_queries.values()], stored_path=GATE_EMBEDDING_CACHE_PATH
    )
    rows = [
        *await _gated_cases("official", official, official_queries),
        *await _gated_cases("dev", dev, dev_queries),
    ]
    return {"embedding_batch_calls": embed_calls, **summarize(rows)}


def main() -> None:
    result = asyncio.run(run(DATASET_PATH.parent / "results" / "system_records.json"))
    OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for label, rules in result["datasets"].items():
        for rule, m in rules.items():
            lost = result["decision"].get(rule, {}).get("gold_lost", {}).get(label, [])
            print(f"[gate-ctx] {label:<8} {rule:<7} ca={m['cases']} recall={m['id_recall']} "
                  f"precision={m['id_precision']} đoạn={m['mean_items']} ký tự={m['mean_chars']} mất={lost}")
    print("embedding_batch_calls", result["embedding_batch_calls"], "| selected", result["selected_rule"])


if __name__ == "__main__":
    main()
