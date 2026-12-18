"""Prompt của Judge RAGAS chuyển sang tiếng Việt, lưu thành tệp cố định để mọi lần chấm dùng lại.

Theo hướng dẫn "Adapting metrics to target language" của RAGAS
(https://docs.ragas.io/en/stable/howtos/customizations/metrics/metrics_language_adaptation/):
với các chỉ số ``ragas.metrics.collections``, gọi ``prompt.adapt(target_language, llm)`` để LLM
dịch các ví dụ few-shot sang ngôn ngữ đích, phần instruction giữ tiếng Anh (mặc định
``adapt_instruction=False``). Ghi chú trong ``ragas.prompt.mixin.PromptMixin.adapt_prompts``
khuyến nghị dịch một lần bằng LLM tốt nhất rồi lưu lại dùng tiếp: bản dịch do LLM sinh không
tất định, nên nếu dịch lại ở mỗi lần chạy thì prompt Judge (và điểm) sẽ khác nhau giữa các lần.

Ngoài ví dụ đã dịch, tệp có thể có ``project_examples``: ví dụ few-shot do project viết thêm, nối sau ví dụ
của RAGAS (tài liệu RAGAS "Modifying prompts in metrics" cho phép thay ví dụ cho hợp miền dùng). Bước tách
mệnh đề có một ví dụ giữ điều kiện đi kèm mệnh đề: đo 18/12/2026, Judge tách câu "sản phẩm có pH dưới 7 và
thoa lúc da còn ẩm sẽ hiệu quả nhất" thành "sản phẩm có tính axit", một mệnh đề câu gốc không hàm ý, rồi
chấm mệnh đề đó là không có trong nguồn. Wanner et al. (2024, arXiv:2403.11903) chỉ ra điểm kiểu FActScore
phụ thuộc cách tách mệnh đề và mỗi mệnh đề con phải được câu gốc hàm ý.

Tạo lại tệp (gọi Judge vài lượt): ``python -m evaluation.metric_prompts``; ``project_examples`` được giữ nguyên.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from evaluation.common import EVALUATION_DIR

TARGET_LANGUAGE = "vietnamese"
PROMPTS_PATH = EVALUATION_DIR / "prompts" / "metric_prompts_vietnamese.json"
# Mọi prompt có ví dụ few-shot của 5 chỉ số RAGAS mà bộ đánh giá dùng: (khóa chỉ số, thuộc tính).
ADAPTED_PROMPTS = (
    ("faithfulness", "statement_generator_prompt"),
    ("faithfulness", "nli_statement_prompt"),
    ("answer_relevancy", "prompt"),
    ("context_precision", "prompt"),
    ("context_recall", "prompt"),
    ("answer_correctness", "statement_generator_prompt"),
    ("answer_correctness", "correctness_classifier_prompt"),
)


def _serialize(prompt: Any) -> dict[str, Any]:
    return {
        "class": type(prompt).__name__,
        "language": prompt.language,
        "instruction": prompt.instruction,
        "examples": [
            {"input": example_in.model_dump(mode="json"), "output": example_out.model_dump(mode="json")}
            for example_in, example_out in prompt.examples
        ],
    }


def apply_saved_prompts(metrics: dict[str, Any], path: Path = PROMPTS_PATH) -> None:
    """Nạp prompt đã dịch vào các chỉ số; dừng nếu thiếu tệp hoặc tệp không khớp phiên bản RAGAS."""

    if not path.is_file():
        raise RuntimeError(
            f"Thiếu {path}. Chạy `python -m evaluation.metric_prompts` để dịch prompt Judge sang tiếng Việt."
        )
    saved = json.loads(path.read_text(encoding="utf-8"))
    for key, attribute in ADAPTED_PROMPTS:
        prompt = getattr(metrics[key], attribute)
        entry = saved[f"{key}.{attribute}"]
        if entry["class"] != type(prompt).__name__ or entry["instruction"] != prompt.instruction:
            # Instruction gốc đổi nghĩa là RAGAS đã đổi prompt: phải dịch lại, không ghép lẫn.
            raise RuntimeError(f"Prompt {key}.{attribute} không khớp phiên bản RAGAS đang cài; hãy dịch lại.")
        if len(entry["examples"]) != len(prompt.examples):
            raise RuntimeError(f"Số ví dụ của {key}.{attribute} không khớp phiên bản RAGAS đang cài.")
        prompt.examples = [
            (prompt.input_model.model_validate(item["input"]), prompt.output_model.model_validate(item["output"]))
            for item in [*entry["examples"], *entry.get("project_examples", [])]
        ]
        prompt.language = entry["language"]


async def adapt_and_save(path: Path = PROMPTS_PATH) -> dict[str, Any]:
    """Dịch ví dụ few-shot của mọi prompt bằng Judge rồi ghi ra ``path``."""

    from evaluation.scoring import DEFAULT_JUDGE_MODEL, build_embeddings, build_judge, build_metrics_raw

    judge, http_client = build_judge(DEFAULT_JUDGE_MODEL)
    try:
        metrics = build_metrics_raw(judge, build_embeddings())
        saved: dict[str, Any] = {"target_language": TARGET_LANGUAGE, "translator_model": DEFAULT_JUDGE_MODEL}
        for key, attribute in ADAPTED_PROMPTS:
            adapted = await getattr(metrics[key], attribute).adapt(target_language=TARGET_LANGUAGE, llm=judge)
            saved[f"{key}.{attribute}"] = _serialize(adapted)
            print(f"Đã dịch {key}.{attribute}: {len(adapted.examples)} ví dụ", flush=True)
    finally:
        await http_client.aclose()
    previous = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    for name, entry in previous.items():
        if isinstance(entry, dict) and entry.get("project_examples") and name in saved:
            saved[name]["project_examples"] = entry["project_examples"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return saved


if __name__ == "__main__":
    from dotenv import load_dotenv

    from evaluation.common import PROJECT_ROOT

    load_dotenv(PROJECT_ROOT / ".env")
    asyncio.run(adapt_and_save())
