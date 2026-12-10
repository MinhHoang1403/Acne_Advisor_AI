"""Cổng bằng chứng tất định sau lần truy hồi đầu tiên.

Khi bằng chứng đã đóng gói đủ mạnh, Agent đi thẳng sang bước sinh câu trả lời mà không gọi
LLM thẩm định lần hai. Ý tưởng "bộ đánh giá truy hồi chấm độ tin cậy rồi chọn hành động theo
ngưỡng" lấy từ Corrective RAG (Yan et al., 2024, arXiv:2401.15884); "chọn đường xử lý theo độ
khó" lấy từ Adaptive-RAG (Jeong et al., 2024, arXiv:2403.14403).

Cổng chỉ mở khi đủ cả hai điều kiện, ngược lại giữ nguyên quyết định của LLM:

1. Mọi đoạn đã đóng gói đều có điểm cross-encoder (reranker không rơi về thứ tự RRF), và điểm
   cao nhất ≥ ``EVIDENCE_GATE_MIN_RERANK_SCORE``.
2. Mọi hoạt chất/biệt dược được nêu trong câu hỏi đều xuất hiện trong ngữ cảnh đã đóng gói
   (biệt dược cũng được tính là có khi đủ mọi hoạt chất cấu thành của nó).

Ngưỡng được hiệu chỉnh bằng ``evaluation/evidence_gate_calibration.py`` theo quy tắc an toàn
τ ≥ 2 × điểm cao nhất của nhóm câu phải từ chối vì thiếu bằng chứng; số đo nằm trong
``evaluation/calibration/evidence_gate.json`` và ``docs/METHODS_AND_FORMULAS.md``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from src.knowledge.normalizer import DrugEntityNormalizer

# Hiệu chỉnh 10/12/2026: điểm cao nhất của 21 câu phải từ chối là 0,3594 → τ = ceil(2 × 0,3594).
EVIDENCE_GATE_MIN_RERANK_SCORE = 0.72

# Chỉ hoạt chất và biệt dược: đây là thực thể mà thiếu bằng chứng thì câu trả lời sai lệch.
GATED_ENTITY_TYPES = frozenset({"active_ingredient", "drug_product"})


@lru_cache(maxsize=1)
def _normalizer() -> DrugEntityNormalizer:
    return DrugEntityNormalizer()


def _entity_key(card: Any) -> str:
    return f"{card.entity_type}:{card.canonical_name.casefold()}"


def missing_question_entities(question: str, context_text: str) -> list[str]:
    """Hoạt chất/biệt dược trong câu hỏi mà ngữ cảnh đã đóng gói không nhắc tới."""

    requested = {
        _entity_key(card): card
        for card in _normalizer().match_alias(question or "")
        if card.entity_type in GATED_ENTITY_TYPES
    }
    if not requested:
        return []
    present = {_entity_key(card) for card in _normalizer().match_alias(context_text or "")}
    missing: list[str] = []
    for key, card in requested.items():
        if key in present:
            continue
        ingredients = {
            f"active_ingredient:{name.casefold()}" for name in (card.active_ingredients or ()) if name
        }
        if card.entity_type == "drug_product" and ingredients and ingredients <= present:
            continue
        missing.append(card.canonical_name)
    return sorted(missing)


def evaluate_evidence_gate(
    question: str,
    packed_context: dict[str, Any] | None,
    *,
    threshold: float = EVIDENCE_GATE_MIN_RERANK_SCORE,
) -> dict[str, Any]:
    """Kết quả cổng kèm lý do, không chứa văn bản y khoa (an toàn để ghi trace)."""

    items = [
        item for item in ((packed_context or {}).get("items") or []) if isinstance(item, dict)
    ]
    scores = [item.get("rerank_score") for item in items]
    numeric = [float(score) for score in scores if isinstance(score, (int, float))]
    result: dict[str, Any] = {
        "threshold": threshold,
        "packed_items": len(items),
        "max_rerank_score": round(max(numeric), 4) if numeric else None,
        "missing_entities": [],
        "passed": False,
    }
    if not items:
        return {**result, "reason": "no_packed_evidence"}
    if len(numeric) != len(scores):
        # Reranker lỗi nên không có điểm: không đủ căn cứ để bỏ bước thẩm định của LLM.
        return {**result, "reason": "reranker_scores_unavailable"}
    if max(numeric) < threshold:
        return {**result, "reason": "below_threshold"}
    context_text = str((packed_context or {}).get("context_text") or "") or "\n".join(
        str(item.get("text") or "") for item in items
    )
    missing = missing_question_entities(question, context_text)
    if missing:
        return {**result, "missing_entities": missing, "reason": "question_entities_not_covered"}
    return {**result, "passed": True, "reason": "evidence_gate_passed"}
