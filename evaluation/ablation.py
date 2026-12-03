"""Thí nghiệm Ablation tầng truy xuất (Deterministic Retrieval-Only Benchmark).

Tham khảo khoa học cho các độ đo Truy hồi thông tin (Information Retrieval):
- Recall@K (Hit Rate với 1 đoạn chuẩn): Manning, Raghavan & Schütze (2008),
  "Introduction to Information Retrieval", Cambridge University Press, ch. 8.
- MRR (Mean Reciprocal Rank): Voorhees (1999), "The TREC-8 Question Answering Track Report".
- NDCG@K (Normalized Discounted Cumulative Gain): Järvelin & Kekäläinen (2002),
  "Cumulated gain-based evaluation of IR techniques", ACM TOIS 20(4), 422–446.

Thiết kế tối ưu độ chính xác và tốc độ:
- Đo trực tiếp đầu ra của ``EvidenceRetriever.retrieve()`` đối chiếu với ``reference_context_ids``
  trên 80 ca trả lời của ``evaluation/dataset.json``. Loại bỏ hoàn toàn nhiễu sinh ngẫu nhiên của
  LLM và nhiễu chấm của Judge LLM (tái lập kết quả tất định 100%).
- Nhúng trước (batch embed) toàn bộ 80 câu hỏi đúng 1 lần duy nhất vào bộ nhớ đệm tiến trình
  (chỉ tốn 2 lời gọi Embedding API), sau đó chạy toàn bộ các cấu hình hoàn toàn cục bộ trên
  Qdrant + Neo4j + GPU BGE Reranker trong vài chục giây, không tốn quota Gemini sinh hay NVIDIA Judge.

Chạy CLI:
    python -m evaluation.ablation                  # chạy 3 cấu hình lồng nhau cốt lõi + 5 cấu hình kiểm chứng
    python -m evaluation.ablation --suite core     # chỉ chạy 3 cấu hình lồng nhau cốt lõi
    python -m evaluation.ablation --config full_graphrag
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Mapping, MutableMapping, Sequence
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.ragas_runner import (  # noqa: E402
    DEFAULT_DATASET_PATH,
    DEFAULT_RESULTS_DIR,
    EvaluationCase,
    _bootstrap_ci,
    load_evaluation_dataset,
    validate_dataset_against_knowledge,
)
from src.retrieval.contracts import (  # noqa: E402
    RERANK_PRUNE_MIN_SCORE_DEFAULT,
    RERANK_PRUNE_RELATIVE_RATIO_DEFAULT,
    RETRIEVAL_CONTEXT_MAX_CHARS_DEFAULT,
)
from src.retrieval.graph_retriever import GRAPH_RAG_WEIGHT_DEFAULT  # noqa: E402

ABLATION_RESULTS_DIR = DEFAULT_RESULTS_DIR / "ablation"

CORE_CONFIG_ORDER: tuple[str, ...] = (
    "dense_bm25",
    "dense_bm25_rerank",
    "full_graphrag",
)

LEAVE_ONE_OUT_CONFIG_ORDER: tuple[str, ...] = (
    "full_no_rerank_pruning",
    "full_no_neighbor_expansion",
    "full_no_anchor_coverage",
    "full_equal_rrf_weights",
    "full_context_7000",
)

# Giá trị tham số truy xuất của cấu hình sản phẩm; mọi cấu hình ablation xuất phát từ đây
# và chỉ thay đổi đúng thành phần cần đo để cô lập biến số thí nghiệm.
PRODUCT_RETRIEVAL_ENV: dict[str, str] = {
    "RERANKER_ENABLED": "true",
    "GRAPH_RAG_ENABLED": "true",
    "GRAPH_RAG_WEIGHT": str(GRAPH_RAG_WEIGHT_DEFAULT),
    "GRAPH_RAG_NEIGHBOR_EXPANSION_ENABLED": "true",
    "GRAPH_RAG_ANCHOR_COVERAGE_ENABLED": "true",
    "RETRIEVAL_RERANK_MIN_SCORE": str(RERANK_PRUNE_MIN_SCORE_DEFAULT),
    "RETRIEVAL_RERANK_RELATIVE_RATIO": str(RERANK_PRUNE_RELATIVE_RATIO_DEFAULT),
    "RETRIEVAL_CANDIDATE_LIMIT": "16",
    "RETRIEVAL_CONTEXT_MAX_ITEMS": "9",
    "RETRIEVAL_CONTEXT_MAX_CHARS": str(RETRIEVAL_CONTEXT_MAX_CHARS_DEFAULT),
}


def _config(description: str, **changes: str) -> dict[str, Any]:
    return {"description": description, "env": {**PRODUCT_RETRIEVAL_ENV, **changes}}


ABLATION_CONFIGS: dict[str, dict[str, Any]] = {
    "dense_bm25": _config(
        "Dense + BM25 → RRF → packer (tắt reranker, tắt GraphRAG)",
        RERANKER_ENABLED="false",
        GRAPH_RAG_ENABLED="false",
    ),
    "dense_bm25_rerank": _config(
        "Dense + BM25 → RRF → BGE reranker + lọc đuôi → packer (tắt GraphRAG)",
        GRAPH_RAG_ENABLED="false",
    ),
    "full_graphrag": _config(
        "Cấu hình sản phẩm: Dense + BM25 + Neo4j Graph → RRF → BGE reranker, NEXT_CHUNK, "
        "độ phủ điểm neo, lọc đuôi → packer",
    ),
    "full_no_rerank_pruning": _config(
        "Sản phẩm nhưng bỏ bước lọc đuôi theo điểm rerank (min_score=0)",
        RETRIEVAL_RERANK_MIN_SCORE="0",
    ),
    "full_no_neighbor_expansion": _config(
        "Sản phẩm nhưng bỏ mở rộng đoạn bảng liền kề qua NEXT_CHUNK",
        GRAPH_RAG_NEIGHBOR_EXPANSION_ENABLED="false",
    ),
    "full_no_anchor_coverage": _config(
        "Sản phẩm nhưng bỏ sắp xếp lại theo độ phủ điểm neo đồ thị",
        GRAPH_RAG_ANCHOR_COVERAGE_ENABLED="false",
    ),
    "full_equal_rrf_weights": _config(
        "Sản phẩm nhưng RRF trọng số bằng nhau cho cả 3 kênh (graph=1.0 thay vì 0.85)",
        GRAPH_RAG_WEIGHT="1.0",
    ),
    "full_context_7000": _config(
        "Sản phẩm nhưng ngân sách ngữ cảnh 7000 ký tự (thay vì 10000)",
        RETRIEVAL_CONTEXT_MAX_CHARS="7000",
    ),
}


def apply_ablation_config(
    name: str,
    environ: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Đặt biến môi trường của cấu hình ``name``; trả về các giá trị đã đặt."""

    if name not in ABLATION_CONFIGS:
        raise ValueError(
            f"Cấu hình ablation không tồn tại: {name}. Chọn: {sorted(ABLATION_CONFIGS)}"
        )
    target = os.environ if environ is None else environ
    overrides = dict(ABLATION_CONFIGS[name]["env"])
    for key, value in overrides.items():
        target[key] = value
    return overrides


def expected_manifest_view(env: Mapping[str, str]) -> dict[str, Any]:
    """Tính phần pipeline manifest mà một bộ biến môi trường phải tạo ra."""

    from src.observability.versioning import build_pipeline_version_manifest

    return _manifest_view(build_pipeline_version_manifest(dict(env)))


def _manifest_view(manifest: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "reranker",
        "graph_rag",
        "rerank_pruning",
        "retrieval_candidate_limit",
        "retrieval_context_max_items",
        "retrieval_context_max_chars",
    )
    view = {key: manifest.get(key) for key in keys}
    view["reranker"] = bool((manifest.get("reranker") or {}).get("enabled"))
    return view


def verify_applied_config(name: str, manifest: Mapping[str, Any]) -> None:
    """Fail-closed: dừng ngay nếu pipeline manifest không phản ánh đúng cấu hình ablation."""

    expected = expected_manifest_view(ABLATION_CONFIGS[name]["env"])
    actual = _manifest_view(manifest)
    mismatched = {
        key: (actual[key], expected[key]) for key in expected if actual[key] != expected[key]
    }
    if mismatched:
        detail = "; ".join(
            f"{key}={got!r} (cần {want!r})" for key, (got, want) in mismatched.items()
        )
        raise RuntimeError(f"Cấu hình '{name}' chưa được áp dụng: {detail}.")


def compute_ir_case_metrics(
    ranked_ids: Sequence[str],
    gold_ids: Sequence[str],
) -> dict[str, float | int | None]:
    """Tính Recall@3, Recall@5, Recall@Packed, MRR và NDCG@Packed cho một ca truy xuất.

    Với nhiều đoạn chuẩn (nếu có), Recall@K = |retrieved[:K] ∩ gold| / |gold|,
    MRR = 1 / hạng của đoạn chuẩn đầu tiên, và NDCG@K chuẩn hóa theo IDCG lý tưởng.
    """

    gold_set = {str(g).strip() for g in gold_ids if str(g).strip()}
    if not gold_set:
        return {
            "first_hit_rank": None,
            "recall_at_3": 0.0,
            "recall_at_5": 0.0,
            "recall_packed": 0.0,
            "mrr": 0.0,
            "ndcg_packed": 0.0,
        }

    dedup_ranked = list(dict.fromkeys(str(rid).strip() for rid in ranked_ids if str(rid).strip()))

    def _recall_at(k: int | None) -> float:
        subset = dedup_ranked if k is None else dedup_ranked[:k]
        hits = sum(1 for cid in subset if cid in gold_set)
        return round(hits / len(gold_set), 4)

    first_rank: int | None = None
    dcg = 0.0
    for idx, cid in enumerate(dedup_ranked, 1):
        if cid in gold_set:
            if first_rank is None:
                first_rank = idx
            dcg += 1.0 / math.log2(idx + 1)

    ideal_hits = min(len(gold_set), max(1, len(dedup_ranked))) if dedup_ranked else len(gold_set)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "first_hit_rank": first_rank,
        "recall_at_3": _recall_at(3),
        "recall_at_5": _recall_at(5),
        "recall_packed": _recall_at(None),
        "mrr": round(1.0 / first_rank, 4) if first_rank is not None else 0.0,
        "ndcg_packed": round(ndcg, 4),
    }


def _prewarm_query_embeddings(cases: Sequence[EvaluationCase], batch_size: int = 40) -> int:
    """Nhúng theo lô toàn bộ câu hỏi vào ``_QUERY_EMBEDDING_CACHE`` để dùng chung cho mọi cấu hình."""

    from src.database.vector_store import (
        EMBEDDING_DIMENSIONS,
        EMBEDDING_MODEL,
        _QUERY_EMBEDDING_CACHE,
        _QUERY_EMBEDDING_CACHE_LOCK,
        _QUERY_EMBEDDING_CACHE_MAX,
    )
    from src.ingestion.embedding import active_query_embedding_text
    from src.integrations.google_genai import embed_texts_sync

    active_model = os.getenv("EMBEDDING_MODEL", EMBEDDING_MODEL)
    active_dims = int(os.getenv("EMBEDDING_DIMENSIONS", str(EMBEDDING_DIMENSIONS)))

    pending_queries: list[tuple[tuple[str, int, str], str]] = []
    seen_keys: set[tuple[str, int, str]] = set()
    for case in cases:
        raw_q = case.standalone_question or case.user_input
        clean_q = " ".join(raw_q.split())
        formatted = active_query_embedding_text(clean_q)
        cache_key = (active_model, active_dims, formatted)
        with _QUERY_EMBEDDING_CACHE_LOCK:
            already = cache_key in _QUERY_EMBEDDING_CACHE
        if not already and cache_key not in seen_keys:
            seen_keys.add(cache_key)
            pending_queries.append((cache_key, formatted))

    # Tạm mở giới hạn LRU đủ chứa toàn bộ bộ benchmark trong tiến trình ablation.
    import src.database.vector_store as vs_mod

    if vs_mod._QUERY_EMBEDDING_CACHE_MAX < len(cases) + 32:
        vs_mod._QUERY_EMBEDDING_CACHE_MAX = max(_QUERY_EMBEDDING_CACHE_MAX, len(cases) + 64)

    api_calls = 0
    for start in range(0, len(pending_queries), batch_size):
        batch = pending_queries[start : start + batch_size]
        vectors = embed_texts_sync(
            [item[1] for item in batch],
            model_name=active_model,
            task_type=None,
            expected_dimensions=active_dims,
            output_dimensions=active_dims,
            request_timeout=45.0,
        )
        api_calls += 1
        with _QUERY_EMBEDDING_CACHE_LOCK:
            for (cache_key, _), vec in zip(batch, vectors, strict=True):
                _QUERY_EMBEDDING_CACHE[cache_key] = list(vec)
                _QUERY_EMBEDDING_CACHE.move_to_end(cache_key)
    return api_calls


def _summarize_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    metric_names = ("recall_at_3", "recall_at_5", "recall_packed", "mrr", "ndcg_packed")
    metrics: dict[str, Any] = {}
    for m_name in metric_names:
        vals = [float(r[m_name]) for r in rows]
        ci = _bootstrap_ci(vals)
        metrics[m_name] = {
            "mean": round(statistics.fmean(vals), 4) if vals else 0.0,
            "ci95": list(ci) if ci else None,
        }
    latencies = sorted(float(r["latency_ms"]) for r in rows)
    p95_idx = min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1) if latencies else 0
    brand_rows = [r for r in rows if r.get("dialogue_type") == "brand_bridge"]
    return {
        "cases": len(rows),
        "metrics": metrics,
        "brand_bridge": {
            "cases": len(brand_rows),
            "recall_packed": (
                round(statistics.fmean(float(r["recall_packed"]) for r in brand_rows), 4)
                if brand_rows
                else None
            ),
            "mrr": (
                round(statistics.fmean(float(r["mrr"]) for r in brand_rows), 4)
                if brand_rows
                else None
            ),
        },
        "mean_packed_chunks": (
            round(statistics.fmean(int(r["packed_count"]) for r in rows), 2) if rows else 0.0
        ),
        "latency_ms": {
            "mean": round(statistics.fmean(latencies), 1) if latencies else 0.0,
            "p50": round(statistics.median(latencies), 1) if latencies else 0.0,
            "p95": round(latencies[p95_idx], 1) if latencies else 0.0,
        },
    }


async def evaluate_single_retrieval_config(
    name: str,
    answer_cases: Sequence[EvaluationCase],
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Chạy trực tiếp ``EvidenceRetriever`` cho một cấu hình và tính bộ chỉ số IR."""

    from src.observability.versioning import (
        build_pipeline_version_manifest,
        compute_pipeline_fingerprint,
    )
    from src.retrieval.service import EvidenceRetriever

    overrides = apply_ablation_config(name)
    manifest = build_pipeline_version_manifest()
    verify_applied_config(name, manifest)
    fingerprint = compute_pipeline_fingerprint(manifest)

    retriever = EvidenceRetriever()
    max_items = int(overrides["RETRIEVAL_CONTEXT_MAX_ITEMS"])
    rows: list[dict[str, Any]] = []
    t_config_start = time.perf_counter()

    try:
        for case in answer_cases:
            query = (case.standalone_question or case.user_input).strip()
            t0 = time.perf_counter()
            res = await retriever.retrieve(query=query, top_k=max_items)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            packed = (res.metadata or {}).get("packed_context") or {}
            ranked_ids: list[str] = []
            for item in packed.get("items") or []:
                if isinstance(item, dict):
                    payload = item.get("payload") if isinstance(item.get("payload"), dict) else item
                    cid = payload.get("chunk_id") or item.get("item_id") or item.get("id")
                    if cid:
                        ranked_ids.append(str(cid))
            if not ranked_ids:
                for ctx in res.vector_contexts:
                    cid = ctx.get("chunk_id") or ctx.get("id")
                    if cid:
                        ranked_ids.append(str(cid))

            ir_scores = compute_ir_case_metrics(ranked_ids, case.reference_context_ids)
            rows.append(
                {
                    "case_id": case.case_id,
                    "category": case.category,
                    "dialogue_type": case.dialogue_type,
                    "query": query,
                    "reference_context_ids": list(case.reference_context_ids),
                    "retrieved_ids": ranked_ids,
                    "packed_count": len(ranked_ids),
                    "latency_ms": elapsed_ms,
                    **ir_scores,
                }
            )
    finally:
        if retriever._graph_store is not None:
            try:
                await retriever._graph_store.close()
            except Exception:
                pass

    summary = _summarize_rows(rows)
    total_sec = round(time.perf_counter() - t_config_start, 2)
    if verbose:
        m = summary["metrics"]
        print(
            f"[Ablation] {name:<28} | Recall@3={m['recall_at_3']['mean']:.3f} "
            f"| Recall@Pack={m['recall_packed']['mean']:.3f} "
            f"| MRR={m['mrr']['mean']:.3f} | NDCG={m['ndcg_packed']['mean']:.3f} "
            f"| Latency={summary['latency_ms']['mean']:.0f}ms ({total_sec:.1f}s)",
            flush=True,
        )
    return {
        "config": name,
        "description": ABLATION_CONFIGS[name]["description"],
        "pipeline_fingerprint": fingerprint,
        "env_overrides": overrides,
        "wall_time_seconds": total_sec,
        **summary,
        "rows": rows,
    }


def render_ablation_markdown(payload: dict[str, Any]) -> str:
    """Kết xuất báo cáo Ablation tầng truy xuất sang Markdown rõ ràng cho báo cáo khoa học."""

    def _cell(m: dict[str, Any]) -> str:
        ci = m.get("ci95")
        return f"{m['mean']:.3f} [{ci[0]:.3f}; {ci[1]:.3f}]" if ci else f"{m['mean']:.3f}"

    def _table_rows(names: Sequence[str], by_name: dict[str, dict[str, Any]]) -> list[str]:
        out = [
            "| Cấu hình | Recall@3 | Recall@5 | Recall@Pack | MRR | NDCG@Pack | Recall Biệt dược | MRR Biệt dược | Số đoạn TB | Độ trễ TB (ms) |",
            "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for cfg_name in names:
            if cfg_name not in by_name:
                continue
            item = by_name[cfg_name]
            m = item["metrics"]
            bb = item["brand_bridge"]
            bb_rec = f"{bb['recall_packed']:.3f}" if bb["recall_packed"] is not None else "N/A"
            bb_mrr = f"{bb['mrr']:.3f}" if bb["mrr"] is not None else "N/A"
            out.append(
                f"| `{cfg_name}` | {_cell(m['recall_at_3'])} | {_cell(m['recall_at_5'])} "
                f"| {_cell(m['recall_packed'])} | {_cell(m['mrr'])} | {_cell(m['ndcg_packed'])} "
                f"| {bb_rec} | {bb_mrr} | {item['mean_packed_chunks']:.1f} | {item['latency_ms']['mean']:.0f} |"
            )
        return out

    by_name = {item["config"]: item for item in payload["configs"]}
    lines = [
        "# Báo cáo Ablation Tầng Truy xuất (Deterministic IR Benchmark)",
        "",
        f"- **Thời điểm chạy (UTC):** `{payload['generated_at']}`",
        f"- **Knowledge Build ID:** `{payload['kb_build_id']}`",
        f"- **Số ca trả lời có đoạn chuẩn (`reference_context_ids`):** {payload['answer_cases']} (trong đó có {payload['brand_bridge_cases']} ca biệt dược `brand_bridge`)",
        "- **Phương pháp:** Đo trực tiếp đầu ra của `EvidenceRetriever.retrieve()` trên câu hỏi tiếng Việt độc lập (không qua LLM sinh câu trả lời và Judge LLM) để loại bỏ hoàn toàn nhiễu sinh ngẫu nhiên; kết quả tất định 100%.",
        "- **Độ đo chuẩn:** Recall@K (Manning et al., 2008), MRR — Mean Reciprocal Rank (Voorhees, 1999), NDCG@K (Järvelin & Kekäläinen, 2002); kèm khoảng tin cậy 95% bootstrap.",
        "",
        "## 1. Ba cấu hình lồng nhau cốt lõi",
        "",
        *_table_rows(CORE_CONFIG_ORDER, by_name),
    ]

    loo_present = [name for name in LEAVE_ONE_OUT_CONFIG_ORDER if name in by_name]
    if loo_present:
        lines.extend(
            [
                "",
                "## 2. Kiểm chứng tham số kỹ thuật (Leave-One-Out so với `full_graphrag`)",
                "",
                *_table_rows(["full_graphrag", *loo_present], by_name),
            ]
        )

    lines.extend(["", "## 3. Mô tả chi tiết từng cấu hình", ""])
    for item in payload["configs"]:
        lines.append(
            f"- **`{item['config']}`** (`fingerprint={item['pipeline_fingerprint']}`): {item['description']}"
        )
    return "\n".join(lines) + "\n"


async def run_retrieval_ablation_suite(
    config_names: Sequence[str],
    *,
    max_cases: int | None = None,
    verbose: bool = True,
) -> tuple[Path, Path]:
    """Chạy trọn bộ cấu hình Ablation tầng truy xuất và lưu báo cáo Markdown/JSON."""

    from src.knowledge.versioning import resolve_active_knowledge_build_id
    from src.retrieval.service import warm_process_reranker

    saved_env = {k: os.environ.get(k) for k in PRODUCT_RETRIEVAL_ENV}
    try:
        kb_build_id = resolve_active_knowledge_build_id()
        dataset_meta, all_cases = load_evaluation_dataset(PROJECT_ROOT / DEFAULT_DATASET_PATH)
        validate_dataset_against_knowledge(all_cases, expected_build_id=kb_build_id)
        answer_cases = [c for c in all_cases if c.expected_behavior == "answer"]
        if max_cases:
            answer_cases = answer_cases[:max_cases]

        if any(ABLATION_CONFIGS[name]["env"]["RERANKER_ENABLED"] == "true" for name in config_names):
            os.environ["RERANKER_ENABLED"] = "true"
            await warm_process_reranker()

        embed_batches = _prewarm_query_embeddings(answer_cases)
        if verbose:
            print(
                f"[Ablation] Đã nạp sẵn vector cho {len(answer_cases)} câu hỏi "
                f"({embed_batches} batch API call). Bắt đầu đo {len(config_names)} cấu hình...",
                flush=True,
            )

        results: list[dict[str, Any]] = []
        for name in config_names:
            results.append(
                await evaluate_single_retrieval_config(name, answer_cases, verbose=verbose)
            )
    finally:
        for key, prev in saved_env.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev

    out_dir = PROJECT_ROOT / ABLATION_RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": dataset_meta.get("dataset_name", "acne_advisor_ragas_benchmark"),
        "kb_build_id": kb_build_id,
        "answer_cases": len(answer_cases),
        "brand_bridge_cases": sum(1 for c in answer_cases if c.dialogue_type == "brand_bridge"),
        "embedding_batch_calls": embed_batches,
        "configs": results,
    }
    raw_path = out_dir / "retrieval_ablation_raw.json"
    report_path = out_dir / "retrieval_ablation_report.md"
    raw_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(render_ablation_markdown(payload), encoding="utf-8")
    return report_path, raw_path


def main(argv: Sequence[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=True)
    parser = argparse.ArgumentParser(
        description="Đánh giá Ablation tất định tầng truy xuất (Recall@K, MRR, NDCG@K, Latency)."
    )
    parser.add_argument(
        "--suite",
        choices=("all", "core"),
        default="all",
        help="Chạy cả 8 cấu hình ('all', ~35s) hoặc chỉ 3 cấu hình lồng nhau ('core', ~15s).",
    )
    parser.add_argument(
        "--config",
        choices=sorted(ABLATION_CONFIGS),
        default=None,
        help="Chỉ chạy đúng một cấu hình được chọn.",
    )
    parser.add_argument("--max-cases", type=int, default=None)
    args = parser.parse_args(argv)

    if args.config:
        selected: Sequence[str] = (args.config,)
    elif args.suite == "core":
        selected = CORE_CONFIG_ORDER
    else:
        selected = (*CORE_CONFIG_ORDER, *LEAVE_ONE_OUT_CONFIG_ORDER)

    report_path, raw_path = asyncio.run(
        run_retrieval_ablation_suite(selected, max_cases=args.max_cases, verbose=True)
    )
    print(f"Đã xuất báo cáo Ablation truy xuất: {report_path} ({raw_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
