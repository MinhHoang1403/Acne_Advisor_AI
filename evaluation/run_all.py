"""Một lệnh chạy toàn bộ bộ đánh giá và ghi kết quả vào ``evaluation/results/``.

    python -m evaluation.run_all                          # đủ 5 bước
    python -m evaluation.run_all --stages safety          # chỉ luật an toàn (offline)
    python -m evaluation.run_all --limit 3 --no-judge --results-dir <thư mục tạm>   # chạy thử

Các bước: ``safety`` (offline) → ``collect`` (chạy agent thật, có checkpoint) → ``score``
(RAGAS + ID + từ chối) → ``ablation`` (truy xuất tất định, dùng truy vấn thật từ collect)
→ ``report`` (summary.json, REPORT.md, figures/). Bước thiếu đầu vào sẽ đọc file của lần trước.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

from evaluation.common import DATASET_PATH, RESULTS_DIR, load_dataset, read_json, write_json  # noqa: E402

STAGES = ("safety", "collect", "score", "ablation", "report")


def _load_if_exists(path: Path) -> Any:
    return read_json(path) if path.is_file() else None


async def run(
    *,
    stages: tuple[str, ...] = STAGES,
    results_dir: Path = RESULTS_DIR,
    limit: int | None = None,
    case_ids: list[str] | None = None,
    use_judge: bool = True,
    judge_model: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Chạy các bước được chọn và trả về summary (cũng được ghi ra đĩa)."""

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    from evaluation import ablation as ablation_mod
    from evaluation import collect, report, safety, scoring
    from evaluation.common import validate_against_knowledge
    from src.knowledge.versioning import resolve_active_knowledge_build_id
    from src.observability.versioning import current_pipeline_fingerprint

    unknown = set(stages) - set(STAGES)
    if unknown:
        raise ValueError(f"Bước không hợp lệ: {sorted(unknown)}")
    dataset, cases = load_dataset(DATASET_PATH)
    if case_ids:
        cases = [c for c in cases if c.case_id in set(case_ids)]
    if limit:
        cases = cases[:limit]
    selected = {c.case_id for c in cases}
    paths = {
        "records": results_dir / "system_records.json",
        "scored": results_dir / "scored_records.json",
        "safety": results_dir / "safety.json",
        "ablation": results_dir / "ablation.json",
    }

    safety_result = _load_if_exists(paths["safety"])
    if "safety" in stages:
        safety_result = safety.evaluate_safety_cases(safety.load_safety_cases())
        write_json(paths["safety"], safety_result)
        if verbose:
            for split in ("holdout", "regression"):
                s = safety_result[split]
                print(f"[safety] {split}: recall={s['recall_any']} exact={s['recall_exact']} "
                      f"false_alarm={s['false_alarm_rate']}", flush=True)

    kb_build_id = dataset.get("knowledge_build_id")
    if {"collect", "ablation"} & set(stages):
        validate_against_knowledge(cases, kb_build_id)
        active = resolve_active_knowledge_build_id()
        if kb_build_id and active != kb_build_id:
            raise ValueError(f"Kho tri thức đang kích hoạt {active} khác build của bộ ca {kb_build_id}.")

    records = [r for r in (_load_if_exists(paths["records"]) or []) if r["case_id"] in selected]
    if "collect" in stages:
        records = await collect.collect_records(cases, paths["records"], verbose=verbose)

    scored = [r for r in (_load_if_exists(paths["scored"]) or []) if r["case_id"] in selected]
    if "score" in stages:
        if not records:
            raise RuntimeError("Chưa có system_records.json: chạy bước collect trước.")
        scored = await scoring.score_records(records, use_judge=use_judge, judge_model=judge_model, verbose=verbose)
        write_json(paths["scored"], scored)

    ablation_result = _load_if_exists(paths["ablation"])
    if "ablation" in stages:
        ablation_result = await ablation_mod.run_ablation(cases, records or None, verbose=verbose)
        write_json(paths["ablation"], ablation_result)

    models = Counter(r.get("actual_model") for r in records if r.get("actual_model"))
    meta = {
        "kb_build_id": kb_build_id,
        "pipeline_fingerprint": current_pipeline_fingerprint(),
        "system_model": models.most_common(1)[0][0] if models else None,
        "judge_model": next((r.get("judge_model") for r in scored if r.get("judge_model")), None),
        "cases_selected": len(cases),
    }
    summary = report.build_summary(meta=meta, scored=scored or None, safety=safety_result, ablation=ablation_result)
    if "report" in stages:
        write_json(results_dir / "summary.json", summary)
        (results_dir / "REPORT.md").write_text(report.render_markdown(summary), encoding="utf-8")
        report.render_figures(summary, results_dir / "figures")
        if verbose:
            print(f"[report] đã ghi {results_dir / 'REPORT.md'}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stages", default=",".join(STAGES), help="Danh sách bước, cách nhau bởi dấu phẩy.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--limit", type=int, default=None, help="Chỉ chạy N ca đầu (chạy thử).")
    parser.add_argument("--cases", default=None, help="Danh sách case_id, cách nhau bởi dấu phẩy.")
    parser.add_argument("--no-judge", action="store_true", help="Bỏ RAGAS, chỉ chấm phần tất định.")
    parser.add_argument("--judge-model", default=None)
    args = parser.parse_args()
    asyncio.run(
        run(
            stages=tuple(s.strip() for s in args.stages.split(",") if s.strip()),
            results_dir=args.results_dir,
            limit=args.limit,
            case_ids=args.cases.split(",") if args.cases else None,
            use_judge=not args.no_judge,
            judge_model=args.judge_model,
        )
    )


if __name__ == "__main__":
    main()
