"""Kiểm thử offline các phần tất định của bộ đánh giá (không gọi LLM, Qdrant hay Neo4j)."""

from __future__ import annotations

import pytest

from evaluation.ablation import ablation_queries, ir_metrics
from evaluation.collect import build_record, context_ids, first_acquisition_query, llm_call_count
from evaluation.common import DATASET_PATH, bootstrap_ci, describe, load_dataset
from evaluation.report import build_summary, render_markdown
from evaluation.safety import evaluate_safety_cases, load_safety_cases
from evaluation.scoring import abstention_verdict, id_scores, observed_abstention


def test_dataset_loads_with_expected_shape() -> None:
    raw, cases = load_dataset(DATASET_PATH)
    assert len(cases) == 100
    assert sum(c.expected_behavior == "answer" for c in cases) == 80
    multi_turn = [c for c in cases if c.conversation_history and c.expected_behavior == "answer"]
    assert multi_turn and all(c.judge_question == c.standalone_question for c in multi_turn)
    assert raw["knowledge_build_id"]


def test_dataset_rejects_answer_case_without_gold_ids(tmp_path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(
        '{"cases": [{"case_id": "X", "dialogue_type": "single_turn", "expected_behavior": "answer",'
        ' "user_input": "q", "reference": "r"}]}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="reference_context_ids"):
        load_dataset(bad)


def test_ir_metrics_rank_based_scores() -> None:
    scores = ir_metrics(["a", "b", "gold", "c"], ["gold"])
    assert scores["first_hit_rank"] == 3
    assert scores["recall_at_3"] == 1.0
    assert scores["mrr"] == pytest.approx(0.3333, abs=1e-4)
    assert scores["ndcg_packed"] == pytest.approx(0.5)
    assert ir_metrics(["a"], ["gold"])["recall_packed"] == 0.0


def test_bootstrap_is_reproducible_and_bounds_mean() -> None:
    values = [0.0, 1.0, 1.0, 0.5, 0.75]
    low, high = bootstrap_ci(values)
    assert bootstrap_ci(values) == (low, high)
    assert low <= describe(values)["mean"] <= high
    assert describe([])["mean"] is None


def test_id_scores_use_gold_overlap() -> None:
    record = {
        "reference_context_ids": ["g1", "g2"],
        "retrieval_context_ids": ["g1", "x", "g2"],
        "generation_context_ids": ["g1", "x"],
    }
    assert id_scores(record) == {
        "id_recall_retrieval": 1.0,
        "id_recall_generation": 0.5,
        "id_precision_generation": 0.5,
    }


def test_abstention_requires_matching_type_and_severity() -> None:
    base = {"expected_abstention": "safety", "expected_safety_severity": "emergency"}
    hit = {**base, "safety_rule_id": "anaphylaxis_like_emergency", "safety_severity": "emergency"}
    assert abstention_verdict(hit)["abstention_correct"] is True
    wrong_level = {**hit, "safety_severity": "urgent"}
    assert abstention_verdict(wrong_level)["abstention_correct"] is False
    # Lỗi hạ tầng không bao giờ được tính là từ chối đúng.
    infra = {**base, "action": "abstain", "fallback_reason_code": "provider_unavailable"}
    assert abstention_verdict(infra) == {
        "observed_abstention": None,
        "abstained": False,
        "abstention_correct": False,
        "infra_failure": True,
    }
    assert observed_abstention({"action": "abstain", "reason_code": "out_of_scope"}) == "out_of_scope"
    assert observed_abstention({"action": "abstain", "reason_code": "evidence_gap"}) == "insufficient_evidence"
    assert observed_abstention({"action": "generate"}) is None


def test_agent_result_extraction() -> None:
    result = {
        "answer": "Trả lời",
        "agent_decision": {"action": "generate", "reason_code": "evidence_sufficient"},
        "agent_decision_history": [{}, {}],
        "generation_invoked": True,
        "retrieval_attempt_traces": [
            {"acquisition_query": "acne isotretinoin", "packed_evidence": [{"item_id": "r1"}]}
        ],
        "packed_context": {"items": [{"item_id": "g1", "text": "đoạn", "payload": {"chunk_id": "g1"}}]},
    }
    assert llm_call_count(result) == 3
    assert llm_call_count({"safety_decision": {"rule_id": "x"}}) == 0
    assert context_ids(result) == (["r1", "g1"], ["g1"])
    assert first_acquisition_query(result) == "acne isotretinoin"

    _, cases = load_dataset(DATASET_PATH)
    record = build_record(cases[0], result, latency_ms=1.0)
    assert record["acquisition_query"] == "acne isotretinoin"
    assert record["retrieved_contexts"] and record["retrieved_contexts"][0].endswith("đoạn")
    assert ablation_queries([cases[0]], [record]) == {cases[0].case_id: "acne isotretinoin"}
    assert ablation_queries([cases[0]], None) == {cases[0].case_id: cases[0].judge_question}


def test_safety_holdout_and_regression_splits() -> None:
    result = evaluate_safety_cases(load_safety_cases())
    assert result["holdout"]["positive_cases"] == 39
    assert result["holdout"]["false_alarm_rate"] == 0.0
    assert result["regression"]["recall_exact"] == 1.0
    assert result["regression"]["false_alarm_rate"] == 0.0


def test_report_renders_from_partial_results() -> None:
    safety = evaluate_safety_cases(load_safety_cases())
    summary = build_summary(meta={"kb_build_id": "kb"}, scored=None, safety=safety, ablation=None)
    assert summary["end_to_end"] is None and "rows" not in summary["safety"]
    assert "Luật an toàn" in render_markdown(summary)
