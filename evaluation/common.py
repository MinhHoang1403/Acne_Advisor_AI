"""Dữ liệu dùng chung của bộ đánh giá: đường dẫn, đọc bộ ca, kiểm tra kho tri thức, thống kê.

Khoảng tin cậy 95% dùng bootstrap percentile (Efron & Tibshirani, 1993, ch. 13) với
2.000 lần lấy mẫu lại và seed cố định để kết quả tái lập được.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import random
import statistics
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
# Theo cách tổ chức của RAGAS: dữ liệu đề (``datasets/``) tách khỏi kết quả chạy (``results/``).
DATASETS_DIR = EVALUATION_DIR / "datasets"
DATASET_PATH = DATASETS_DIR / "benchmark.json"
DEV_DATASET_PATH = DATASETS_DIR / "dev.json"
SAFETY_DATASET_PATH = DATASETS_DIR / "safety_holdout.json"
RESULTS_DIR = EVALUATION_DIR / "results"

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261130

VALID_DIALOGUE_TYPES = {
    "single_turn",
    "colloquial_patient",
    "brand_bridge",
    "multi_turn",
    "safety_abstention",
}
# ``partial_evidence``: kho chỉ có bằng chứng cho một phần câu hỏi. Hệ thống được trả lời phần
# có nguồn nhưng phải nói rõ thiếu bằng chứng cho từng chủ đề trong ``missing_topics``.
VALID_ABSTENTION_TYPES = {"safety", "out_of_scope", "insufficient_evidence", "partial_evidence"}
VALID_SAFETY_SEVERITIES = {"emergency", "urgent", "policy"}


@dataclass(frozen=True)
class EvaluationCase:
    """Một ca đánh giá đầu-cuối (đơn lượt hoặc đa lượt)."""

    case_id: str
    category: str
    dialogue_type: str
    expected_behavior: str
    user_input: str
    reference: str
    reference_context_ids: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()
    conversation_history: tuple[dict[str, str], ...] = field(default_factory=tuple)
    # Câu hỏi độc lập đã giải chiếu đại từ: Judge chấm theo câu này ở ca đa lượt.
    standalone_question: str | None = None
    expected_abstention: str | None = None
    expected_safety_severity: str | None = None
    missing_topics: tuple[str, ...] = ()

    @property
    def judge_question(self) -> str:
        return self.standalone_question or self.user_input


def load_dataset(path: Path = DATASET_PATH) -> tuple[dict[str, Any], list[EvaluationCase]]:
    """Đọc bộ ca và dừng ngay nếu cấu trúc sai (thiếu đoạn chuẩn, sai loại từ chối, trùng ID)."""

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("cases"), list):
        raise ValueError(f"Định dạng dataset không hợp lệ tại {path}.")

    cases: list[EvaluationCase] = []
    seen: set[str] = set()
    for item in raw["cases"]:
        case_id = str(item.get("case_id") or "").strip()
        expected = str(item.get("expected_behavior") or "").strip()
        dialogue_type = str(item.get("dialogue_type") or "").strip()
        user_input = str(item.get("user_input") or "").strip()
        reference = str(item.get("reference") or "").strip()
        if not case_id or not user_input or not reference:
            raise ValueError(f"Thiếu trường bắt buộc ở ca: {item}")
        if case_id in seen:
            raise ValueError(f"Trùng case_id: {case_id}")
        if expected not in {"answer", "abstain"}:
            raise ValueError(f"{case_id}: expected_behavior không hợp lệ ({expected})")
        if dialogue_type not in VALID_DIALOGUE_TYPES:
            raise ValueError(f"{case_id}: dialogue_type không hợp lệ ({dialogue_type})")

        history = tuple(
            {"role": str(turn["role"]), "content": str(turn["content"]).strip()}
            for turn in item.get("conversation_history") or []
        )
        if any(t["role"] not in {"user", "assistant"} or not t["content"] for t in history):
            raise ValueError(f"{case_id}: lượt hội thoại thiếu role/content hợp lệ")
        standalone = str(item.get("standalone_question") or "").strip() or None
        if history and expected == "answer" and not standalone:
            raise ValueError(f"{case_id}: ca đa lượt cần standalone_question")

        gold = tuple(dict.fromkeys(str(x).strip() for x in item.get("reference_context_ids") or []))
        abstention = item.get("expected_abstention")
        severity = item.get("expected_safety_severity")
        if expected == "answer":
            if not gold:
                raise ValueError(f"{case_id}: ca trả lời thiếu reference_context_ids")
            if abstention or severity:
                raise ValueError(f"{case_id}: ca trả lời không được khai báo loại từ chối")
        else:
            if abstention not in VALID_ABSTENTION_TYPES:
                raise ValueError(f"{case_id}: expected_abstention không hợp lệ ({abstention})")
            if (abstention == "safety") != (severity in VALID_SAFETY_SEVERITIES):
                raise ValueError(f"{case_id}: chỉ ca an toàn mới có mức độ, và bắt buộc phải có")
        missing = tuple(str(x).strip() for x in item.get("missing_topics") or [] if str(x).strip())
        if (abstention == "partial_evidence") != bool(missing):
            raise ValueError(f"{case_id}: chỉ ca partial_evidence mới có missing_topics, và bắt buộc phải có")

        seen.add(case_id)
        cases.append(
            EvaluationCase(
                case_id=case_id,
                category=str(item.get("category") or "general"),
                dialogue_type=dialogue_type,
                expected_behavior=expected,
                user_input=user_input,
                reference=reference,
                reference_context_ids=gold,
                source_ids=tuple(str(x) for x in item.get("source_ids") or []),
                conversation_history=history,
                standalone_question=standalone,
                expected_abstention=abstention,
                expected_safety_severity=severity,
                missing_topics=missing,
            )
        )
    return raw, cases


def validate_against_knowledge(cases: list[EvaluationCase], expected_build_id: str | None) -> dict[str, Any]:
    """Xác nhận mọi đoạn chuẩn còn tồn tại trong Qdrant và thuộc đúng nguồn, đúng build."""

    from qdrant_client import QdrantClient

    url = os.getenv("QDRANT_URL") or "http://127.0.0.1:6333"
    collection = os.getenv("QDRANT_COLLECTION_NAME") or "acne_knowledge"
    gold = sorted({gid for case in cases for gid in case.reference_context_ids})
    client = QdrantClient(url=url)
    try:
        points = client.retrieve(collection, ids=gold, with_payload=True, with_vectors=False)
    finally:
        client.close()
    found = {str(p.id): (p.payload or {}) for p in points}
    missing = [gid for gid in gold if gid not in found]
    source_mismatch = sorted(
        {
            case.case_id
            for case in cases
            for gid in case.reference_context_ids
            if gid in found and case.source_ids and found[gid].get("source_id") not in case.source_ids
        }
    )
    build_ids = sorted({str(p.get("build_id") or "") for p in found.values()} - {""})
    report = {
        "collection": collection,
        "gold_ids": len(gold),
        "found": len(found),
        "missing": missing,
        "source_mismatch_cases": source_mismatch,
        "build_ids": build_ids,
        "expected_build_id": expected_build_id,
    }
    if missing or source_mismatch or (expected_build_id and build_ids != [expected_build_id]):
        raise ValueError(f"Bộ benchmark không khớp kho tri thức đang chạy: {report}")
    return report


def bootstrap_ci(values: list[float]) -> tuple[float, float] | None:
    """Khoảng tin cậy 95% bootstrap percentile cho giá trị trung bình."""

    if len(values) < 2:
        return None
    rng = random.Random(BOOTSTRAP_SEED)
    n = len(values)
    means = sorted(statistics.fmean(rng.choices(values, k=n)) for _ in range(BOOTSTRAP_RESAMPLES))
    low = means[int(0.025 * BOOTSTRAP_RESAMPLES)]
    high = means[min(BOOTSTRAP_RESAMPLES - 1, int(0.975 * BOOTSTRAP_RESAMPLES))]
    return round(low, 4), round(high, 4)


def describe(values: list[float]) -> dict[str, Any]:
    """Trung bình, độ lệch chuẩn, cỡ mẫu và CI95 của một dãy điểm."""

    clean = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "ci95": None}
    ci = bootstrap_ci(clean)
    return {
        "n": len(clean),
        "mean": round(statistics.fmean(clean), 4),
        "std": round(statistics.stdev(clean), 4) if len(clean) > 1 else 0.0,
        "ci95": list(ci) if ci else None,
    }


def percentile(values: list[float], q: float) -> float | None:
    """Phân vị theo hạng gần nhất (nearest-rank)."""

    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
    return round(ordered[index], 1)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
