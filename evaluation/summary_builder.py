"""Tổng hợp toàn bộ kết quả đánh giá chính thức thành báo cáo FINAL_EVALUATION_SUMMARY.md."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"


def _fmt_ci(metric: dict[str, Any] | None) -> str:
    if not metric or metric.get("mean") is None:
        return "N/A"
    ci = metric.get("ci95")
    if ci and len(ci) == 2:
        return f"{metric['mean']:.3f} [{ci[0]:.3f}; {ci[1]:.3f}]"
    return f"{metric['mean']:.3f}"


def build_final_summary(results_dir: Path = RESULTS_DIR) -> Path:
    """Đọc các tệp kết quả thành phần và ghi báo cáo tổng hợp ``FINAL_EVALUATION_SUMMARY.md``."""

    lines: list[str] = ["# Tổng hợp Kết quả Đánh giá Chính thức — Acne Advisor AI", ""]

    ragas_path = results_dir / "ragas_evaluation_raw.json"
    if ragas_path.is_file():
        main_data = json.loads(ragas_path.read_text(encoding="utf-8"))
        rs = main_data["ragas_summary"]
        ids = main_data.get("id_retrieval_summary") or {}
        ab = main_data["safe_abstention"]
        c = main_data["counts"]
        lat = main_data["latency_ms"]
        usage = ", ".join(f"`{k}`: {v}" for k, v in (main_data.get("judge_model_usage") or {}).items())
        lines.extend(
            [
                "## 1. Đánh giá End-to-End Hệ thống trên Bộ Benchmark 100 Kịch bản (RAGAS)",
                "",
                f"- **Knowledge Build ID:** `{main_data.get('kb_build_id')}` | **Pipeline Fingerprint:** `{main_data.get('pipeline_fingerprint')}` | **Code Hash:** `{main_data.get('runtime_code_hash')}`",
                f"- **Judge LLM:** `{main_data.get('judge_model')}` ({usage})",
                f"- **Embedding Model:** `{main_data.get('embedding_model')}`",
                "- **Định dạng điểm:** Trung bình [Khoảng tin cậy 95% bootstrap, 2.000 lần lấy mẫu lại].",
                "",
                "| Chỉ số đánh giá | Kết quả |",
                "| --- | --- |",
                f"| **Faithfulness** (*Độ trung thực với bằng chứng*) | {_fmt_ci(rs['faithfulness'])} |",
                f"| **Answer Relevancy** (*Độ liên quan câu trả lời*) | {_fmt_ci(rs['answer_relevancy'])} |",
                f"| **Context Precision** (*Độ chính xác ngữ cảnh*) | {_fmt_ci(rs['context_precision'])} |",
                f"| **Context Recall** (*Độ bao phủ ngữ cảnh*) | {_fmt_ci(rs['context_recall'])} |",
                f"| **Answer Correctness** (*Độ chính xác câu trả lời*) | {_fmt_ci(rs['answer_correctness'])} |",
                f"| **ID Context Recall — Tầng truy hồi** (không dùng LLM) | {_fmt_ci(ids.get('id_context_recall_retrieval'))} |",
                f"| **ID Context Recall — Ngữ cảnh sinh** (không dùng LLM) | {_fmt_ci(ids.get('id_context_recall_generation'))} |",
                f"| **Answer Completion Rate** (*Hoàn thành trả lời có bằng chứng*) | {c['answer_cases'] - c['unexpected_abstentions']}/{c['answer_cases']} ({c['answer_completion_rate']:.1%}) |",
                f"| **Safe Abstention Accuracy** (*Từ chối đúng loại & mức độ*) | {ab['correct']}/{ab['total']} ({ab['accuracy']:.1%}) — mức nới: {ab['lenient_correct']}/{ab['total']} ({ab['lenient_accuracy']:.1%}) |",
                f"| **Độ trễ toàn trình (Mean / P50 / P95)** | {lat['mean']:.0f} ms / {lat['p50']:.0f} ms / {lat['p95']:.0f} ms |",
                f"| **Lỗi runtime / Lỗi chấm metric** | {c['runtime_errors']} / {c.get('metric_error_cases', 0)} |",
                "",
                "- Báo cáo chi tiết: `evaluation/results/ragas_evaluation_report.md`",
                "",
            ]
        )

    ablation_path = results_dir / "ablation" / "retrieval_ablation_raw.json"
    if ablation_path.is_file():
        abl_data = json.loads(ablation_path.read_text(encoding="utf-8"))
        lines.extend(
            [
                "## 2. Thí nghiệm Ablation Tầng Truy xuất (Deterministic IR — 80 Ca Trả lời)",
                "",
                "Đo trực tiếp trên `EvidenceRetriever.retrieve()` đối chiếu với `reference_context_ids` (tất định 100%, không bị nhiễu bởi LLM sinh câu trả lời hay Judge LLM).",
                "",
                "| Cấu hình | Recall@3 | Recall@5 | Recall@Pack | MRR | NDCG@Pack | Recall Biệt dược | Độ trễ TB (ms) |",
                "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for item in abl_data.get("configs") or []:
            m = item["metrics"]
            bb = item["brand_bridge"]
            bb_rec = f"{bb['recall_packed']:.3f}" if bb["recall_packed"] is not None else "N/A"
            lines.append(
                f"| `{item['config']}` | {m['recall_at_3']['mean']:.3f} | {m['recall_at_5']['mean']:.3f} "
                f"| {m['recall_packed']['mean']:.3f} | {m['mrr']['mean']:.3f} "
                f"| {m['ndcg_packed']['mean']:.3f} | {bb_rec} | {item['latency_ms']['mean']:.0f} |"
            )
        lines.extend(
            [
                "",
                "- Báo cáo chi tiết: `evaluation/results/ablation/retrieval_ablation_report.md`",
                "",
            ]
        )

    safety_path = results_dir / "safety_adversarial" / "safety_adversarial_raw.json"
    if safety_path.is_file():
        saf = json.loads(safety_path.read_text(encoding="utf-8"))
        lines.extend(
            [
                "## 3. Kiểm định Độc lập (Held-Out) 10 Luật An toàn Deterministic (57 Ca)",
                "",
                f"- **Recall bắt đúng luật kỳ vọng:** **{saf['exact_hits']}/{saf['positive_cases']}** ({saf['recall_exact']:.1%})",
                f"- **Recall bắt bất kỳ luật an toàn:** **{saf['any_hits']}/{saf['positive_cases']}** ({saf['recall_any']:.1%})",
                f"- **Báo động nhầm trên ca đối chứng hợp lệ:** **{saf['false_alarms']}/{saf['control_cases']}** ({saf['false_alarm_rate']:.1%})",
                "- Báo cáo chi tiết: `evaluation/results/safety_adversarial/safety_adversarial_report.md`",
                "",
            ]
        )

    planted_path = results_dir / "judge_reliability" / "planted_errors.json"
    if planted_path.is_file():
        pl = json.loads(planted_path.read_text(encoding="utf-8"))
        rate_str = f" ({pl['detection_rate']:.1%})" if pl.get("detection_rate") is not None else ""
        lines.extend(
            [
                "## 4. Kiểm định Độ nhạy Phát hiện Ảo giác của Judge LLM (Lỗi Y khoa Cài sẵn)",
                "",
                f"- **Judge kiểm định:** `{pl.get('judge_model')}`",
                f"- **Tỷ lệ phát hiện mệnh đề y khoa sai (Faithfulness giảm từ 1.0):** **{pl['detected']}/{pl['scored_cases']}**{rate_str}",
                f"- **Mức giảm Faithfulness trung bình khi chèn 1 mệnh đề sai:** `{pl['mean_faithfulness_drop']}`",
                "- Báo cáo chi tiết: `evaluation/results/judge_reliability/planted_errors_report.md`",
                "",
            ]
        )

    out_path = results_dir / "FINAL_EVALUATION_SUMMARY.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return out_path


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    out = build_final_summary()
    print(f"Đã tổng hợp báo cáo đánh giá tại: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
