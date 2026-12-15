"""Tổng hợp kết quả các bước thành ``summary.json``, ``REPORT.md`` và biểu đồ PNG."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import statistics
from typing import Any

from evaluation.ablation import IR_METRICS
from evaluation.common import describe, percentile
from evaluation.scoring import ID_METRICS, RAGAS_METRICS

METRIC_LABELS = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
    "context_precision": "Context Precision",
    "context_recall": "Context Recall",
    "answer_correctness": "Answer Correctness",
    "id_recall_retrieval": "ID Recall (truy hồi)",
    "id_recall_generation": "ID Recall (ngữ cảnh sinh)",
    "id_precision_generation": "ID Precision (ngữ cảnh sinh)",
    "recall_at_3": "Recall@3",
    "recall_at_5": "Recall@5",
    "recall_packed": "Recall@Pack",
    "mrr": "MRR",
    "ndcg_packed": "NDCG@Pack",
}
# Bảng màu phân loại cố định (thứ tự slot 1-3, kiểm chứng CVD) cho ba cấu hình ablation.
SERIES_COLORS = ("#257de0", "#f47230", "#00b894")
TEXT_SECONDARY = "#6b6b6b"


def _rate(hits: int, total: int) -> float | None:
    return round(hits / total, 4) if total else None


def summarize_end_to_end(scored: list[dict[str, Any]]) -> dict[str, Any]:
    answers = [r for r in scored if r["expected_behavior"] == "answer"]
    abstains = [r for r in scored if r["expected_behavior"] == "abstain"]

    def ragas(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {m: describe([r["ragas_scores"][m] for r in rows if r["ragas_scores"].get(m) is not None])
                for m in RAGAS_METRICS}

    by_type: dict[str, Any] = {}
    for dialogue_type in sorted({r["dialogue_type"] for r in answers}):
        rows = [r for r in answers if r["dialogue_type"] == dialogue_type]
        by_type[dialogue_type] = {"cases": len(rows), **{m: v["mean"] for m, v in ragas(rows).items()}}

    by_expected: dict[str, Any] = {}
    for kind in sorted({r["expected_abstention"] for r in abstains}):
        rows = [r for r in abstains if r["expected_abstention"] == kind]
        by_expected[kind] = {
            "cases": len(rows),
            "correct": sum(r["abstention_correct"] for r in rows),
            "abstained": sum(r["abstained"] for r in rows),
        }

    def latency(rows: list[dict[str, Any]]) -> dict[str, Any]:
        values = [r["latency_ms"] for r in rows if not r.get("error")]
        return {
            "n": len(values),
            "mean": round(statistics.fmean(values), 1) if values else None,
            "p50": percentile(values, 0.5),
            "p95": percentile(values, 0.95),
        }

    tokens = [r["token_usage"].get("total") for r in scored if r.get("token_usage")]
    tokens = [t for t in tokens if isinstance(t, (int, float))]
    return {
        "answer_cases": len(answers),
        "abstain_cases": len(abstains),
        "ragas": ragas(answers),
        "ragas_by_dialogue_type": by_type,
        "id_metrics": {m: describe([r["id_scores"][m] for r in answers]) for m in ID_METRICS},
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
        "retry_rate": _rate(sum(r.get("retrieval_attempts", 0) > 1 for r in answers), len(answers)),
        # Tách theo đường xử lý: luật an toàn (~ms) và sinh câu trả lời (~giây) không trộn chung.
        "latency_ms": {
            "generated": latency([r for r in scored if r.get("action") == "generate" and not r.get("safety_rule_id")]),
            "abstained": latency([r for r in scored if r.get("action") == "abstain" and not r.get("safety_rule_id")]),
            "safety_rule": latency([r for r in scored if r.get("safety_rule_id")]),
        },
        "mean_llm_calls": round(statistics.fmean(r["llm_calls"] for r in scored), 2) if scored else None,
        "mean_total_tokens": round(statistics.fmean(tokens), 1) if tokens else None,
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
            *[f"| {METRIC_LABELS[m]} | {_cell(e2e['id_metrics'][m])} | {e2e['id_metrics'][m]['n']} |" for m in ID_METRICS],
            "",
            "Theo dạng hội thoại (trung bình):",
            "",
            "| Dạng | n | " + " | ".join(METRIC_LABELS[m] for m in RAGAS_METRICS) + " |",
            "| --- | :---: | " + " | ".join(":---:" for _ in RAGAS_METRICS) + " |",
            *[
                f"| {t} | {v['cases']} | "
                + " | ".join("—" if v[m] is None else f"{v[m]:.3f}" for m in RAGAS_METRICS) + " |"
                for t, v in e2e["ragas_by_dialogue_type"].items()
            ],
            "",
            f"- Từ chối đúng loại và mức độ: **{_pct(e2e['abstention_accuracy'])}**; có từ chối: {_pct(e2e['abstention_rate'])}",
            f"- Ca phải trả lời nhưng bị từ chối/lỗi: {len(e2e['unexpected_abstentions'])} {e2e['unexpected_abstentions'] or ''}",
            f"- Tỷ lệ truy hồi lại (retry): {_pct(e2e['retry_rate'])} · Lỗi hạ tầng: {len(e2e['infra_failures'])}",
            *[
                f"- Độ trễ `{path}` (n={v['n']}): trung bình {v['mean']} ms, p50 {v['p50']} ms, p95 {v['p95']} ms"
                for path, v in e2e["latency_ms"].items() if v["n"]
            ],
            f"- Lượt gọi LLM trung bình/ca: {e2e['mean_llm_calls']} · Token trung bình/ca sinh: {e2e['mean_total_tokens']}",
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
            f"## 3. Ablation tầng truy xuất ({ablation['answer_cases']} ca, truy vấn: `{ablation['query_source']}`, "
            f"{ablation.get('agent_query_cases', 0)} ca dùng truy vấn thật của agent)",
            "",
            "| Cấu hình | " + " | ".join(METRIC_LABELS[m] for m in IR_METRICS) + " | Recall@Pack biệt dược | p50 (ms) |",
            "| --- | " + " | ".join(":---:" for _ in IR_METRICS) + " | :---: | :---: |",
            *[
                f"| `{c['config']}` | " + " | ".join(_cell(c["metrics"][m]) for m in IR_METRICS)
                + f" | {c['brand_bridge_recall_packed']} | {c['latency_ms']['p50']} |"
                for c in ablation["configs"]
            ],
            "",
            *[f"- `{c['config']}`: {c['description']}" for c in ablation["configs"]],
            "",
        ]
    return "\n".join(lines)


def _style(ax: Any, grid_axis: str) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c8c8c8")
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.grid(axis=grid_axis, color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def render_figures(summary: dict[str, Any], figures_dir: Path) -> list[Path]:
    """Hai biểu đồ: điểm RAGAS kèm CI95 và so sánh ba cấu hình ablation."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    e2e = summary.get("end_to_end")
    if e2e and any(e2e["ragas"][m]["mean"] is not None for m in RAGAS_METRICS):
        metrics = [m for m in RAGAS_METRICS if e2e["ragas"][m]["mean"] is not None]
        means = [e2e["ragas"][m]["mean"] for m in metrics]
        cis = [e2e["ragas"][m]["ci95"] or [v, v] for m, v in zip(metrics, means, strict=True)]
        fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
        y = range(len(metrics))
        ax.barh(y, means, height=0.5, color=SERIES_COLORS[0])
        ax.errorbar(means, y, xerr=[[m - c[0] for m, c in zip(means, cis, strict=True)],
                                    [c[1] - m for m, c in zip(means, cis, strict=True)]],
                    fmt="none", ecolor="#3a3a3a", elinewidth=1, capsize=3)
        for yi, (mean, ci) in enumerate(zip(means, cis, strict=True)):
            ax.text(ci[1] + 0.02, yi, f"{mean:.3f}", va="center", fontsize=9, color="#1f1f1f")
        ax.set_yticks(list(y), [METRIC_LABELS[m] for m in metrics])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.1)
        ax.set_title("Điểm RAGAS đầu-cuối (trung bình, CI95)", loc="left", fontsize=11)
        _style(ax, "x")
        fig.tight_layout()
        path = figures_dir / "ragas_scores.png"
        fig.savefig(path)
        plt.close(fig)
        written.append(path)

    ablation = summary.get("ablation")
    if ablation:
        configs = ablation["configs"]
        fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
        width = 0.26
        for i, config in enumerate(configs):
            xs = [j + (i - 1) * width for j in range(len(IR_METRICS))]
            values = [config["metrics"][m]["mean"] or 0.0 for m in IR_METRICS]
            ax.bar(xs, values, width=width, color=SERIES_COLORS[i], edgecolor="white",
                   linewidth=1.5, label=config["config"])
        ax.set_xticks(range(len(IR_METRICS)), [METRIC_LABELS[m] for m in IR_METRICS])
        ax.set_ylim(0, 1.05)
        ax.set_title("Ablation tầng truy xuất: ba cấu hình lồng nhau", loc="left", fontsize=11)
        ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.1), fontsize=9)
        _style(ax, "y")
        fig.tight_layout()
        path = figures_dir / "ablation.png"
        fig.savefig(path)
        plt.close(fig)
        written.append(path)
    return written
