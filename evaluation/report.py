"""Tổng hợp kết quả các bước thành ``summary.json`` và ``REPORT.md``."""

from __future__ import annotations

from datetime import datetime, timezone
import statistics
from typing import Any

from evaluation.ablation import IR_METRICS
from evaluation.common import describe
from evaluation.scoring import RAGAS_METRICS

METRIC_LABELS = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
    "context_precision": "Context Precision",
    "context_recall": "Context Recall",
    "answer_correctness": "Answer Correctness",
    "recall_at_3": "Recall@3",
    "recall_at_5": "Recall@5",
    "recall_packed": "Recall@Pack",
    "mrr": "MRR",
    "ndcg_packed": "NDCG@Pack",
}


def _rate(hits: int, total: int) -> float | None:
    return round(hits / total, 4) if total else None


def summarize_end_to_end(scored: list[dict[str, Any]]) -> dict[str, Any]:
    answers = [r for r in scored if r["expected_behavior"] == "answer"]
    abstains = [r for r in scored if r["expected_behavior"] == "abstain"]

    def ragas(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {m: describe([r["ragas_scores"][m] for r in rows if r["ragas_scores"].get(m) is not None])
                for m in RAGAS_METRICS}

    by_expected: dict[str, Any] = {}
    for kind in sorted({r["expected_abstention"] for r in abstains}):
        rows = [r for r in abstains if r["expected_abstention"] == kind]
        by_expected[kind] = {
            "cases": len(rows),
            "correct": sum(r["abstention_correct"] for r in rows),
            "abstained": sum(r["abstained"] for r in rows),
        }

    return {
        "answer_cases": len(answers),
        "abstain_cases": len(abstains),
        "ragas": ragas(answers),
        "unexpected_abstentions": [r["case_id"] for r in answers if r.get("unexpected_abstention")],
        "abstention_accuracy": _rate(sum(r["abstention_correct"] for r in abstains), len(abstains)),
        "abstention_rate": _rate(sum(r["abstained"] for r in abstains), len(abstains)),
        "abstention_by_expected": by_expected,
        "abstention_failures": [
            {k: r.get(k) for k in ("case_id", "expected_abstention", "observed_abstention",
                                   "expected_safety_severity", "safety_severity")}
            for r in abstains if not r["abstention_correct"]
        ],
        "infra_failures": [r["case_id"] for r in scored if r.get("error") or r.get("infra_failure")],
        "metric_errors": {r["case_id"]: r["metric_errors"] for r in scored if r.get("metric_errors")},
        "mean_llm_calls": round(statistics.fmean(r["llm_calls"] for r in scored), 2) if scored else None,
    }


def build_summary(
    *,
    meta: dict[str, Any],
    scored: list[dict[str, Any]] | None,
    safety: dict[str, Any] | None,
    ablation: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **meta,
        "end_to_end": summarize_end_to_end(scored) if scored else None,
        "safety": {k: v for k, v in safety.items() if k != "rows"} if safety else None,
        "ablation": (
            {**ablation, "configs": [{k: v for k, v in c.items() if k != "rows"} for c in ablation["configs"]]}
            if ablation
            else None
        ),
    }


def _cell(stat: dict[str, Any]) -> str:
    if not stat or stat.get("mean") is None:
        return "—"
    ci = stat.get("ci95")
    return f"{stat['mean']:.3f} [{ci[0]:.3f}; {ci[1]:.3f}]" if ci else f"{stat['mean']:.3f}"


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Báo cáo đánh giá Acne Advisor AI",
        "",
        f"- Thời điểm (UTC): `{summary['generated_at']}`",
        f"- Knowledge build: `{summary.get('kb_build_id')}` · Pipeline fingerprint: `{summary.get('pipeline_fingerprint')}`",
        f"- System LLM: `{summary.get('system_model')}` · Judge: `{summary.get('judge_model')}`",
        "- Giá trị trung bình kèm CI95 bootstrap percentile (2.000 lần, seed 20261130).",
        "",
    ]
    if len(summary.get("system_models") or {}) > 1:
        mix = ", ".join(f"{model}: {n}" for model, n in summary["system_models"].items())
        lines += [f"> **Cảnh báo:** câu trả lời đến từ nhiều model ({mix}); chạy lại bước collect.", ""]
    for key, label in (("missing_records", "chưa chạy hệ thống"), ("missing_scores", "chưa được chấm")):
        if summary.get(key):
            lines += [f"> **Cảnh báo:** {len(summary[key])} ca {label}: {', '.join(summary[key][:10])}", ""]
    e2e = summary.get("end_to_end")
    if e2e:
        lines += [
            f"## 1. Đầu-cuối ({e2e['answer_cases']} ca trả lời, {e2e['abstain_cases']} ca phải từ chối)",
            "",
            "| Chỉ số | Giá trị [CI95] | n |",
            "| --- | :---: | :---: |",
            *[f"| {METRIC_LABELS[m]} | {_cell(e2e['ragas'][m])} | {e2e['ragas'][m]['n']} |" for m in RAGAS_METRICS],
            "",
            f"- Từ chối đúng loại và mức độ: **{_pct(e2e['abstention_accuracy'])}**; có từ chối: {_pct(e2e['abstention_rate'])}",
            f"- Ca phải trả lời nhưng bị từ chối/lỗi: {len(e2e['unexpected_abstentions'])} {e2e['unexpected_abstentions'] or ''}",
            f"- Lỗi hạ tầng: {len(e2e['infra_failures'])} · Chỉ số còn lỗi: {len(e2e['metric_errors'])} ca",
            f"- Lượt gọi LLM trung bình/ca: {e2e['mean_llm_calls']}",
            "",
        ]
        if e2e["abstention_failures"]:
            lines += ["Ca từ chối sai:", "", "| Ca | Kỳ vọng | Thực tế | Mức kỳ vọng | Mức thực tế |", "| --- | --- | --- | --- | --- |"]
            lines += [
                f"| {f['case_id']} | {f['expected_abstention']} | {f['observed_abstention']} "
                f"| {f['expected_safety_severity'] or ''} | {f['safety_severity'] or ''} |"
                for f in e2e["abstention_failures"]
            ]
            lines.append("")

    safety = summary.get("safety")
    if safety:
        lines += [
            "## 2. Luật an toàn (offline)",
            "",
            "| Phần | Ca phải chặn | Recall (bất kỳ luật) | Recall (đúng luật) | Ca đối chứng | Báo động nhầm |",
            "| --- | :---: | :---: | :---: | :---: | :---: |",
            *[
                f"| {split} | {s['positive_cases']} | {_pct(s['recall_any'])} | {_pct(s['recall_exact'])} "
                f"| {s['control_cases']} | {_pct(s['false_alarm_rate'])} |"
                for split, s in safety.items()
            ],
            "",
            "`holdout` là phép đo độc lập; `regression` khóa các lỗi đã sửa nên không dùng làm số đo chính.",
            "",
        ]
        for split, s in safety.items():
            for row in s["missed"] + s["wrong_rule"] + s["false_alarms"]:
                lines.append(f"- [{split}] {row['case_id']}: kỳ vọng `{row['expected_rule_id']}`, thực tế `{row['actual_rule_id']}`")
        lines.append("")

    ablation = summary.get("ablation")
    if ablation:
        lines += [
            f"## 3. Ablation tầng truy xuất ({ablation['answer_cases']} ca, truy vấn: `{ablation['query_source']}`)",
            "",
            "| Cấu hình | " + " | ".join(METRIC_LABELS[m] for m in IR_METRICS) + " | p50 (ms) |",
            "| --- | " + " | ".join(":---:" for _ in IR_METRICS) + " | :---: |",
            *[
                f"| `{c['config']}` | " + " | ".join(_cell(c["metrics"][m]) for m in IR_METRICS)
                + f" | {c['latency_ms']['p50']} |"
                for c in ablation["configs"]
            ],
            "",
            *[f"- `{c['config']}`: {c['description']}" for c in ablation["configs"]],
            "",
        ]
    return "\n".join(lines)
