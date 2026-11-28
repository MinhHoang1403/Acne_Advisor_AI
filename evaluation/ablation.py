"""Thí nghiệm ablation: đo đóng góp của từng bước truy xuất trên cùng bộ 100 ca RAGAS.

Ablation = lần lượt tắt từng thành phần, chạy lại cùng bộ câu hỏi và cùng judge, rồi so sánh
ghép cặp. Hai nhóm cấu hình:

1. Ba cấu hình lồng nhau (mỗi cấu hình chỉ khác cấu hình trước đúng một thành phần):
   ``dense_bm25`` -> ``dense_bm25_rerank`` -> ``full_graphrag`` (cấu hình sản phẩm).
2. Bỏ-từng-bước (leave-one-out) so với ``full_graphrag``: mỗi cấu hình tắt đúng một bước có
   hệ số tự đặt chưa có nguồn kiểm chứng (RULES.md mục 2), để quyết định giữ hay gỡ bằng số đo:
   ``full_no_rerank_pruning``, ``full_no_neighbor_expansion``, ``full_no_anchor_coverage``,
   ``full_equal_rrf_weights`` (RRF trọng số bằng nhau như Cormack et al., 2009) và
   ``full_context_7000`` (ngân sách đã chọn trong nghiên cứu packing nội bộ).

Mọi cấu hình dùng **một judge cố định, tắt chuỗi dự phòng**, để chênh lệch điểm phản ánh hệ
thống chứ không phải việc đổi giám khảo. Mỗi cấu hình đặt **toàn bộ** tham số truy xuất (không
chỉ tham số khác biệt) để giá trị trong ``.env`` không thể lọt vào làm lệch thí nghiệm. Cấu hình
chỉ được áp dụng qua biến môi trường mà runtime đã đọc sẵn, không sửa mã sản phẩm; pipeline
manifest của từng cấu hình được kiểm tra trước khi tốn quota và ghi vào kết quả.

Chạy CLI (mỗi cấu hình một tiến trình, có checkpoint riêng để chạy tiếp khi hết quota ngày).
Không chạy song song nhiều cấu hình: các tiến trình sẽ tranh giới hạn tần suất của judge.
    python -m evaluation.ablation run --config full_graphrag
    python -m evaluation.ablation run --config full_no_rerank_pruning
So sánh:
    python -m evaluation.paired_comparison         --baseline evaluation/results/ablation/full_graphrag/ragas_evaluation_raw.json         --candidate evaluation/results/ablation/full_no_rerank_pruning/ragas_evaluation_raw.json         --baseline-label "Sản phẩm" --candidate-label "Bỏ lọc đuôi"         --title "Ablation: đóng góp của bước lọc đuôi sau rerank"         --output evaluation/results/ablation/compare_rerank_pruning.md
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Mapping, MutableMapping, Sequence
import os
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.ragas_runner import (  # noqa: E402
    DEFAULT_DATASET_PATH,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGE_PROVIDER,
    DEFAULT_RESULTS_DIR,
    export_evaluation_artifacts,
    load_evaluation_dataset,
    run_system_on_dataset,
    score_records_with_ragas,
    summarize_evaluation,
)

from src.retrieval.contracts import (  # noqa: E402
    RERANK_PRUNE_MIN_SCORE_DEFAULT,
    RERANK_PRUNE_RELATIVE_RATIO_DEFAULT,
    RETRIEVAL_CONTEXT_MAX_CHARS_DEFAULT,
)
from src.retrieval.graph_retriever import GRAPH_RAG_WEIGHT_DEFAULT  # noqa: E402

ABLATION_RESULTS_DIR = DEFAULT_RESULTS_DIR / "ablation"

# Giá trị tham số truy xuất của cấu hình sản phẩm. Mọi cấu hình ablation xuất phát từ đây và
# chỉ đổi đúng các khóa cần tắt, nên hai cấu hình bất kỳ khác nhau ở đúng thành phần được đo.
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
        "Sản phẩm nhưng bỏ bước lọc đuôi theo điểm rerank (0.18 / 0.22)",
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
        "Sản phẩm nhưng RRF trọng số bằng nhau cho cả 3 kênh (graph 1.0 thay vì 0.85)",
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
        raise ValueError(f"Cấu hình ablation không tồn tại: {name}. Chọn: {sorted(ABLATION_CONFIGS)}")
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
    """Fail-closed: dừng nếu pipeline manifest không phản ánh đúng cấu hình ablation đã chọn.

    Tránh trường hợp chạy cả ngày quota rồi mới phát hiện biến môi trường bị ghi đè.
    """

    expected = expected_manifest_view(ABLATION_CONFIGS[name]["env"])
    actual = _manifest_view(manifest)
    mismatched = {key: (actual[key], expected[key]) for key in expected if actual[key] != expected[key]}
    if mismatched:
        detail = "; ".join(f"{key}={got!r} (cần {want!r})" for key, (got, want) in mismatched.items())
        raise RuntimeError(f"Cấu hình '{name}' chưa được áp dụng: {detail}.")


async def run_ablation_config(
    name: str,
    *,
    judge_model: str,
    judge_provider: str,
    embedding_model: str,
    max_cases: int | None = None,
    verbose: bool = True,
) -> Path:
    """Chạy hệ thống + chấm RAGAS cho một cấu hình ablation và xuất báo cáo riêng."""

    from src.knowledge.versioning import resolve_active_knowledge_build_id
    from src.observability.versioning import (
        build_pipeline_version_manifest,
        compute_pipeline_fingerprint,
    )

    overrides = apply_ablation_config(name)
    manifest = build_pipeline_version_manifest()
    verify_applied_config(name, manifest)
    fingerprint = compute_pipeline_fingerprint(manifest)

    out_dir: Path = ABLATION_RESULTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_meta, cases = load_evaluation_dataset(PROJECT_ROOT / DEFAULT_DATASET_PATH)
    if max_cases:
        cases = cases[:max_cases]

    system_model = os.getenv("GOOGLE_MODEL", "gemini-3.5-flash-lite")
    system_records = await run_system_on_dataset(
        cases,
        llm_provider="gemini",
        llm_model=system_model,
        allow_model_fallback=False,
        case_delay_seconds=1.5,
        checkpoint_path=out_dir / "system_checkpoint.json",
        verbose=verbose,
    )
    scored = await score_records_with_ragas(
        system_records,
        judge_model=judge_model,
        judge_provider=judge_provider,
        fallback_judge_models=(),
        embedding_model=embedding_model,
        checkpoint_path=out_dir / "scored_checkpoint.json",
        verbose=verbose,
    )
    summary = summarize_evaluation(
        scored,
        dataset_meta=dataset_meta,
        judge_model=judge_model,
        embedding_model=embedding_model,
        kb_build_id=resolve_active_knowledge_build_id(),
    )
    summary["ablation"] = {
        "config": name,
        "description": ABLATION_CONFIGS[name]["description"],
        "env_overrides": overrides,
        "pipeline_fingerprint": fingerprint,
        "system_model": system_model,
    }
    _, raw_path = export_evaluation_artifacts(summary, output_dir=out_dir)
    return raw_path


def main(argv: Sequence[str] | None = None) -> int:
    from dotenv import load_dotenv

    # Nạp .env trước, sau đó cấu hình ablation mới ghi đè đúng các biến cần thay đổi.
    load_dotenv(PROJECT_ROOT / ".env", override=True)

    parser = argparse.ArgumentParser(description="Chạy ablation các bước truy xuất trên bộ RAGAS.")
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run")
    run_cmd.add_argument("--config", required=True, choices=sorted(ABLATION_CONFIGS))
    run_cmd.add_argument("--judge", default=None, help="Judge model (mặc định RAGAS_JUDGE_MODEL).")
    run_cmd.add_argument("--judge-provider", default=None)
    run_cmd.add_argument(
        "--embedding-model",
        default=os.getenv("RAGAS_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
    )
    run_cmd.add_argument("--max-cases", type=int, default=None, help="Chỉ chạy N ca đầu (thử nhanh).")
    args = parser.parse_args(argv)

    judge_model = (args.judge or os.getenv("RAGAS_JUDGE_MODEL") or DEFAULT_JUDGE_MODEL).strip()
    judge_provider = (
        args.judge_provider or os.getenv("RAGAS_JUDGE_PROVIDER") or DEFAULT_JUDGE_PROVIDER
    ).strip()
    raw_path = asyncio.run(
        run_ablation_config(
            args.config,
            judge_model=judge_model,
            judge_provider=judge_provider,
            embedding_model=args.embedding_model,
            max_cases=args.max_cases,
        )
    )
    print(f"Đã ghi kết quả ablation: {raw_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
