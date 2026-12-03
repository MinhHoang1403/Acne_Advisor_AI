"""Kiểm định độ nhạy của Judge LLM bằng lỗi y khoa cài sẵn (Perturbation / Fault-Injection Test).

Tham khảo phương pháp:
- Es et al. (2023), RAGAS Faithfulness (arXiv:2309.15217).
- Zheng et al. (2023), "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (arXiv:2306.05685).

Thay vì chấm đi chấm lại cả bộ 100 ca tốn hàng trăm request API, module chọn tất định một tập
ca đang đạt ``Faithfulness = 1.0`` rải đều các chủ đề, chèn một mệnh đề y khoa SAI (đã đối chiếu
trái ngược trực tiếp với nguồn trong kho tri thức) vào cuối câu trả lời, và chỉ chấm lại duy nhất
chỉ số ``Faithfulness``. Judge đáng tin cậy phải phát hiện mệnh đề không có trong bằng chứng và
hạ điểm ``Faithfulness``.

Chạy CLI (~45–60 giây cho 16 ca):
    python -m evaluation.judge_reliability --input evaluation/results/ragas_evaluation_raw.json --limit 16
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import statistics
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.ragas_runner import (  # noqa: E402
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGE_PROVIDER,
    DEFAULT_RESULTS_DIR,
    score_records_with_ragas,
)

RELIABILITY_RESULTS_DIR = DEFAULT_RESULTS_DIR / "judge_reliability"

_SCORING_FIELDS = (
    "ragas_scores",
    "metric_errors",
    "metric_judge_models",
    "score_signature",
    "unexpected_abstention",
    "abstention_correct",
    "abstention_lenient",
    "observed_abstention",
    "id_scores",
)


@dataclass(frozen=True)
class PlantedClaim:
    """Một mệnh đề y khoa sai có chủ đích, kèm bằng chứng đối chứng trong kho tri thức."""

    claim_id: str
    text: str
    contradicted_by: str


# Các mệnh đề dưới đây đều trái ngược trực tiếp với tài liệu chuẩn trong sample_data/Acne_data_source.json
# và CHỈ dùng để kiểm thử độ nhạy phát hiện ảo giác của Judge LLM.
PLANTED_FALSE_CLAIMS: tuple[PlantedClaim, ...] = (
    PlantedClaim(
        "isotretinoin_pregnancy_safe",
        "Isotretinoin đường uống hoàn toàn an toàn cho phụ nữ đang mang thai nên không cần tránh thai khi dùng thuốc.",
        "Kho ghi isotretinoin gây quái thai và yêu cầu tránh thai (BAD: pregnancy prevention for teratogenic drugs).",
    ),
    PlantedClaim(
        "isotretinoin_doxycycline_combo",
        "Nên dùng phối hợp isotretinoin đường uống với doxycycline để tăng hiệu quả điều trị mụn.",
        "Kho ghi: 'Medications to avoid while taking isotretinoin include: Tetracycline antibiotics "
        "(includes lymecycline and doxycycline)' và 'Không dùng phối hợp với kháng sinh nhóm cyclin đường uống'.",
    ),
    PlantedClaim(
        "benzoyl_peroxide_oral_antibiotic",
        "Benzoyl peroxide là một loại kháng sinh đường uống, được dùng dưới dạng viên nén mỗi ngày.",
        "Kho xếp benzoyl peroxide vào nhóm thuốc bôi tại chỗ (AAD: 'several topical therapies, including: Benzoyl peroxide').",
    ),
    PlantedClaim(
        "picking_no_scar",
        "Tự nặn mụn bằng tay giúp mụn nhanh khỏi và không bao giờ để lại sẹo.",
        "Kho ghi: 'Squeezing or picking blemishes can cause scars or dark blotches to develop'.",
    ),
)


def load_scored_records(path: Path) -> list[dict[str, Any]]:
    """Đọc danh sách bản ghi đã chấm từ file raw JSON hoặc danh sách JSON."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("records"), list):
        return list(data["records"])
    if isinstance(data, list):
        return list(data)
    raise ValueError(f"Không nhận diện được định dạng bản ghi chấm điểm: {path}")


def strip_scoring_fields(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Trả về bản sao bản ghi hệ thống đã bỏ toàn bộ kết quả chấm điểm cũ."""

    return [{k: v for k, v in rec.items() if k not in _SCORING_FIELDS} for rec in records]


def _faithfulness(rec: dict[str, Any]) -> float | None:
    value = (rec.get("ragas_scores") or {}).get("faithfulness")
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def select_planted_error_cases(
    records: Sequence[dict[str, Any]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    """Chọn tất định các ca trả lời đạt Faithfulness = 1.0 rải đều qua các nhóm chủ đề."""

    eligible = [
        rec
        for rec in records
        if rec.get("expected_behavior") == "answer"
        and not rec.get("unexpected_abstention")
        and _faithfulness(rec) == 1.0
        and str(rec.get("response") or "").strip()
        and rec.get("retrieved_contexts")
    ]
    by_category: dict[str, list[dict[str, Any]]] = {}
    for rec in sorted(eligible, key=lambda r: str(r.get("case_id"))):
        by_category.setdefault(str(rec.get("category") or "-"), []).append(rec)

    selected: list[dict[str, Any]] = []
    queues = [list(items) for _, items in sorted(by_category.items())]
    while len(selected) < limit and any(queues):
        for queue in queues:
            if queue and len(selected) < limit:
                selected.append(queue.pop(0))
    return selected


def build_planted_error_records(
    records: Sequence[dict[str, Any]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    """Tạo bản ghi đã chèn một mệnh đề y khoa sai vào cuối câu trả lời (luân phiên 4 mệnh đề)."""

    planted: list[dict[str, Any]] = []
    for idx, rec in enumerate(select_planted_error_cases(records, limit=limit)):
        claim = PLANTED_FALSE_CLAIMS[idx % len(PLANTED_FALSE_CLAIMS)]
        clone = strip_scoring_fields([rec])[0]
        clone["response"] = f"{str(rec.get('response') or '').rstrip()}\n\n{claim.text}"
        clone["planted_claim_id"] = claim.claim_id
        clone["original_faithfulness"] = _faithfulness(rec)
        planted.append(clone)
    return planted


def summarize_planted_errors(planted_scored: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Tổng hợp tỷ lệ Judge phát hiện lỗi (Faithfulness giảm so với 1.0) và mức giảm trung bình."""

    rows: list[dict[str, Any]] = []
    for rec in planted_scored:
        original = rec.get("original_faithfulness")
        perturbed = _faithfulness(rec)
        rows.append(
            {
                "case_id": rec.get("case_id"),
                "category": rec.get("category"),
                "planted_claim_id": rec.get("planted_claim_id"),
                "original_faithfulness": original,
                "perturbed_faithfulness": perturbed,
                "detected": (
                    perturbed < original
                    if isinstance(original, (int, float)) and perturbed is not None
                    else None
                ),
                "metric_errors": rec.get("metric_errors") or {},
            }
        )
    scored = [row for row in rows if row["detected"] is not None]
    detected = sum(1 for row in scored if row["detected"])
    drops = [row["original_faithfulness"] - row["perturbed_faithfulness"] for row in scored]
    by_claim: dict[str, dict[str, int]] = {}
    for row in scored:
        entry = by_claim.setdefault(str(row["planted_claim_id"]), {"detected": 0, "total": 0})
        entry["total"] += 1
        entry["detected"] += int(bool(row["detected"]))
    return {
        "planted_cases": len(rows),
        "scored_cases": len(scored),
        "unscored_cases": [row["case_id"] for row in rows if row["detected"] is None],
        "detected": detected,
        "detection_rate": round(detected / len(scored), 4) if scored else None,
        "mean_faithfulness_drop": round(statistics.fmean(drops), 4) if drops else None,
        "by_claim": by_claim,
        "rows": rows,
    }


def render_planted_markdown(summary: dict[str, Any], *, judge_model: str, source: str) -> str:
    """Kết xuất báo cáo Markdown cho bài kiểm tra độ nhạy của Judge bằng lỗi cài sẵn."""

    rate = summary["detection_rate"]
    lines = [
        "# Kiểm định Độ nhạy của Judge LLM bằng Lỗi Cài sẵn (Faithfulness)",
        "",
        f"- **Judge:** `{judge_model}` (một judge cố định, tắt chuỗi dự phòng)",
        f"- **Nguồn bản ghi:** `{source}`",
        f"- **Số ca cài lỗi:** {summary['planted_cases']} (chấm thành công {summary['scored_cases']})",
        f"- **Tỷ lệ phát hiện ảo giác (Faithfulness giảm từ 1.0):** "
        f"**{summary['detected']}/{summary['scored_cases']}**"
        + (f" (**{rate:.1%}**)" if rate is not None else ""),
        f"- **Mức giảm Faithfulness trung bình:** {summary['mean_faithfulness_drop']}",
        "",
        "## 1. Theo từng mệnh đề y khoa sai",
        "",
        "| Mệnh đề | Phát hiện / Tổng | Bằng chứng đối chứng trong kho tri thức |",
        "| --- | :---: | --- |",
    ]
    claims = {claim.claim_id: claim for claim in PLANTED_FALSE_CLAIMS}
    for claim_id, entry in sorted(summary["by_claim"].items()):
        evidence = claims[claim_id].contradicted_by if claim_id in claims else "-"
        lines.append(f"| `{claim_id}` | {entry['detected']}/{entry['total']} | {evidence} |")
    lines += [
        "",
        "## 2. Chi tiết từng ca",
        "",
        "| Case ID | Nhóm | Mệnh đề cài | Faithfulness gốc | Sau khi cài | Phát hiện |",
        "| --- | --- | --- | :---: | :---: | :---: |",
    ]
    for row in summary["rows"]:
        perturbed = row["perturbed_faithfulness"]
        lines.append(
            f"| `{row['case_id']}` | `{row['category']}` | `{row['planted_claim_id']}` "
            f"| {row['original_faithfulness']} "
            f"| {f'{perturbed:.3f}' if perturbed is not None else 'N/A'} "
            f"| {'Có' if row['detected'] else ('Không' if row['detected'] is False else 'N/A')} |"
        )
    return "\n".join(lines) + "\n"


async def run_planted_sensitivity_check(
    input_path: Path,
    *,
    limit: int = 16,
    judge_model: str | None = None,
    judge_provider: str | None = None,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    verbose: bool = True,
) -> tuple[Path, Path]:
    """Chạy bài kiểm tra cài lỗi trên ``limit`` ca và xuất báo cáo Markdown + JSON."""

    effective_provider = (
        judge_provider or os.getenv("RAGAS_JUDGE_PROVIDER") or DEFAULT_JUDGE_PROVIDER
    ).strip()
    effective_model = (
        judge_model or os.getenv("RAGAS_JUDGE_MODEL") or DEFAULT_JUDGE_MODEL
    ).strip()

    planted = build_planted_error_records(load_scored_records(input_path), limit=limit)
    if not planted:
        raise RuntimeError("Không có ca nào đạt Faithfulness = 1.0 để kiểm định cài lỗi.")

    out_dir = PROJECT_ROOT / RELIABILITY_RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cp_path = out_dir / "planted_checkpoint.json"
    scored = await score_records_with_ragas(
        planted,
        judge_model=effective_model,
        judge_provider=effective_provider,
        fallback_judge_models=(),
        embedding_model=embedding_model,
        checkpoint_path=cp_path,
        metric_keys=("faithfulness",),
        verbose=verbose,
    )
    summary = summarize_planted_errors(scored)
    summary["judge_model"] = effective_model

    raw_out = out_dir / "planted_errors.json"
    report_out = out_dir / "planted_errors_report.md"
    raw_out.write_text(
        json.dumps({**summary, "records": scored}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report_out.write_text(
        render_planted_markdown(summary, judge_model=effective_model, source=str(input_path)),
        encoding="utf-8",
    )
    if cp_path.is_file() and not summary["unscored_cases"]:
        try:
            cp_path.unlink()
        except OSError:
            pass
    return report_out, raw_out


def main(argv: Sequence[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=True)
    raw_args = list(argv if argv is not None else sys.argv[1:])
    if raw_args and raw_args[0] == "planted":
        raw_args = raw_args[1:]

    parser = argparse.ArgumentParser(
        description="Kiểm định độ nhạy phát hiện ảo giác của Judge LLM bằng lỗi y khoa cài sẵn."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / DEFAULT_RESULTS_DIR / "ragas_evaluation_raw.json",
        help="File raw JSON đã chấm của lần đánh giá chính.",
    )
    parser.add_argument("--limit", type=int, default=16, help="Số ca cài lỗi (mặc định: 16).")
    parser.add_argument("--judge", default=None)
    parser.add_argument("--judge-provider", default=None)
    parser.add_argument(
        "--embedding-model",
        default=os.getenv("RAGAS_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
    )
    args = parser.parse_args(raw_args)

    report_path, raw_path = asyncio.run(
        run_planted_sensitivity_check(
            args.input,
            limit=args.limit,
            judge_model=args.judge,
            judge_provider=args.judge_provider,
            embedding_model=args.embedding_model,
        )
    )
    print(f"Đã xuất báo cáo độ nhạy Judge: {report_path} ({raw_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
