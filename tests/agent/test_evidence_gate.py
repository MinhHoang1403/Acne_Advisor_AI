"""Cổng bằng chứng: đi thẳng sang generate khi bằng chứng mạnh, ngược lại giữ quyết định LLM."""

from __future__ import annotations

import pytest

from src.agent.evidence_gate import EVIDENCE_GATE_MIN_RERANK_SCORE, evaluate_evidence_gate
from src.agent.nodes import workflow

HIGH = EVIDENCE_GATE_MIN_RERANK_SCORE + 0.2
LOW = EVIDENCE_GATE_MIN_RERANK_SCORE - 0.1


def _packed(*items: tuple[str, float | None]) -> dict:
    return {
        "context_text": "\n\n".join(text for text, _ in items),
        "items": [{"item_id": f"c{i}", "text": text, "rerank_score": score} for i, (text, score) in enumerate(items)],
    }


def test_gate_opens_only_with_strong_scores_and_covered_entities() -> None:
    strong = _packed(("Tretinoin bôi buổi tối.", HIGH), ("Rửa mặt nhẹ nhàng.", 0.1))
    assert evaluate_evidence_gate("Tretinoin bôi lúc nào?", strong)["reason"] == "evidence_gate_passed"

    weak = _packed(("Tretinoin bôi buổi tối.", LOW))
    assert evaluate_evidence_gate("Tretinoin bôi lúc nào?", weak)["reason"] == "below_threshold"

    # Câu hỏi nêu hoạt chất không có trong ngữ cảnh thì vẫn phải hỏi LLM.
    uncovered = evaluate_evidence_gate("Adapalene và tretinoin khác gì?", strong)
    assert uncovered["passed"] is False
    assert uncovered["missing_entities"] == ["adapalene"]


def test_brand_is_covered_by_all_of_its_active_ingredients() -> None:
    ingredients = _packed(("Adapalene kết hợp benzoyl peroxide giảm mụn viêm.", HIGH))
    assert evaluate_evidence_gate("Epiduo dùng thế nào?", ingredients)["passed"] is True
    partial = _packed(("Adapalene là retinoid.", HIGH))
    assert evaluate_evidence_gate("Epiduo dùng thế nào?", partial)["missing_entities"] == ["Epiduo"]


def test_gate_turns_itself_off_when_reranker_scores_are_missing() -> None:
    fallback = _packed(("Tretinoin bôi buổi tối.", HIGH), ("Đoạn RRF không có điểm.", None))
    assert evaluate_evidence_gate("Tretinoin bôi lúc nào?", fallback)["reason"] == "reranker_scores_unavailable"
    assert evaluate_evidence_gate("Tretinoin?", {"items": []})["reason"] == "no_packed_evidence"


@pytest.mark.asyncio
async def test_decide_node_skips_llm_when_gate_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    async def must_not_call(_state):
        raise AssertionError("LLM không được gọi khi cổng mở")

    monkeypatch.setattr(workflow, "select_agent_action", must_not_call)
    result = await workflow.decide_node(
        {
            "retrieval_attempt": 1,
            "retrieval_status": "ok",
            "normalized_question": "Tretinoin bôi lúc nào?",
            "packed_context": _packed(("Tretinoin bôi buổi tối.", HIGH)),
            "agent_decision_history": [{"action": "retrieve"}],
        }
    )

    decision = result["agent_decision"]
    assert result["next_action"] == "generate"
    assert decision["reason_code"] == "evidence_sufficient" and decision["provider"] == "system"
    assert decision["direct_supporting_evidence_ids"] is None
    assert decision["evidence_gate"]["reason"] == "evidence_gate_passed"
    assert result["agent_decision_history"][-1]["action"] == "generate"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        {"packed_context": _packed(("Tretinoin bôi buổi tối.", LOW))},
        {"retrieval_status": "degraded_bm25"},
        {"retrieval_attempt": 2},
        {"normalized_question": "Adapalene bôi lúc nào?"},
    ],
)
async def test_decide_node_keeps_llm_decision_when_gate_stays_closed(
    monkeypatch: pytest.MonkeyPatch, overrides: dict
) -> None:
    calls = []

    async def fake_select(state):
        calls.append(state)
        return {"next_action": "abstain", "agent_decision": {"action": "abstain", "reason_code": "evidence_gap"}}

    monkeypatch.setattr(workflow, "select_agent_action", fake_select)
    state = {
        "retrieval_attempt": 1,
        "retrieval_status": "ok",
        "normalized_question": "Tretinoin bôi lúc nào?",
        "packed_context": _packed(("Tretinoin bôi buổi tối.", HIGH)),
        **overrides,
    }
    result = await workflow.decide_node(state)

    assert len(calls) == 1
    assert result["next_action"] == "abstain"
