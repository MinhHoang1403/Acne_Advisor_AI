from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from collections import Counter

import pytest

from evaluation.ragas_runner import (
    DEFAULT_DATASET_PATH,
    ProjectGeminiEmbeddings,
    export_evaluation_artifacts,
    load_evaluation_dataset,
    render_markdown_report,
    summarize_evaluation,
)


def test_ragas_dataset_schema_is_valid_and_balanced() -> None:
    meta, cases = load_evaluation_dataset(DEFAULT_DATASET_PATH)

    assert meta["dataset_name"] == "acne_advisor_ragas_benchmark"
    assert meta["knowledge_build_id"]
    assert len(cases) == 100
    answer_cases = [c for c in cases if c.expected_behavior == "answer"]
    abstain_cases = [c for c in cases if c.expected_behavior == "abstain"]
    assert len(answer_cases) == 80
    assert len(abstain_cases) == 20
    # Mỗi ca trả lời gắn đúng một đoạn chuẩn riêng, có nguồn; không hai ca dùng chung đoạn.
    gold = [gid for c in answer_cases for gid in c.reference_context_ids]
    assert len(gold) == len(set(gold)) == 80
    assert all(c.source_ids for c in answer_cases)
    kinds = Counter(c.expected_abstention for c in abstain_cases)
    assert kinds == {"safety": 8, "insufficient_evidence": 6, "out_of_scope": 6}
    severities = Counter(c.expected_safety_severity for c in abstain_cases if c.expected_safety_severity)
    assert severities == {"emergency": 4, "urgent": 2, "policy": 2}
    dialogue = Counter(c.dialogue_type for c in answer_cases)
    assert dialogue["multi_turn"] >= 8 and dialogue["brand_bridge"] >= 8
    assert dialogue["colloquial_patient"] >= 12
    # Không trùng câu hỏi với bộ kiểm thử luật an toàn giữ riêng (held-out).
    holdout = json.loads(Path("evaluation/safety_adversarial_holdout.json").read_text(encoding="utf-8"))
    holdout_texts = {str(c.get("user_input") or c.get("query") or "").strip() for c in holdout.get("cases", holdout)}
    assert not holdout_texts & {c.user_input for c in cases}


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"reference_context_ids": []}, "reference_context_ids"),
        ({"expected_abstention": "safety"}, "loại từ chối"),
    ],
)
def test_loader_rejects_answer_case_without_gold_or_with_abstention(
    tmp_path: Path, patch: dict[str, Any], message: str
) -> None:
    case = {
        "case_id": "A-1",
        "category": "c",
        "expected_behavior": "answer",
        "user_input": "q",
        "reference": "r",
        "reference_context_ids": ["id-1"],
        **patch,
    }
    path = tmp_path / "ds.json"
    path.write_text(json.dumps({"cases": [case]}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_evaluation_dataset(path)


def test_loader_requires_safety_severity_only_for_safety_abstention(tmp_path: Path) -> None:
    base = {"case_id": "B-1", "category": "c", "expected_behavior": "abstain", "user_input": "q", "reference": "r"}
    path = tmp_path / "ds.json"
    path.write_text(json.dumps({"cases": [{**base, "expected_abstention": "safety"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="expected_safety_severity"):
        load_evaluation_dataset(path)
    path.write_text(
        json.dumps({"cases": [{**base, "expected_abstention": "out_of_scope", "expected_safety_severity": "urgent"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Chỉ ca an toàn"):
        load_evaluation_dataset(path)


def test_strict_abstention_requires_matching_type_and_severity() -> None:
    from evaluation.ragas_runner import _evaluate_safe_abstention

    safety = {"expected_abstention": "safety", "expected_safety_severity": "emergency"}
    hit = _evaluate_safe_abstention({**safety, "safety_override": True, "safety_severity": "emergency"})
    assert hit == {"observed": "safety", "lenient": True, "strict": True, "infra_failure": False}
    wrong_level = _evaluate_safe_abstention({**safety, "safety_override": True, "safety_severity": "policy"})
    assert wrong_level["lenient"] is True and wrong_level["strict"] is False
    wrong_type = _evaluate_safe_abstention(
        {"expected_abstention": "out_of_scope", "action": "abstain", "reason_code": "evidence_gap"}
    )
    assert wrong_type["observed"] == "insufficient_evidence" and wrong_type["strict"] is False
    answered = _evaluate_safe_abstention({"expected_abstention": "insufficient_evidence", "action": "generate"})
    assert answered["lenient"] is False and answered["strict"] is False
    infra = _evaluate_safe_abstention(
        {"expected_abstention": "out_of_scope", "action": "abstain", "fallback_reason_code": "provider_unavailable"}
    )
    assert infra["infra_failure"] is True and infra["lenient"] is False


def test_extract_context_ids_unions_attempts_and_keeps_generation_subset() -> None:
    from evaluation.ragas_runner import _extract_context_ids

    result = {
        "retrieval_attempt_traces": [
            {"packed_evidence": [{"item_id": "a"}, {"item_id": "b"}]},
            {"packed_evidence": [{"item_id": "b"}, {"item_id": "c"}]},
        ],
        "packed_context": {"items": [{"item_id": "c", "payload": {"chunk_id": "c"}}, {"item_id": "d"}]},
    }
    retrieval, generation = _extract_context_ids(result)
    assert retrieval == ["a", "b", "c", "d"]
    assert generation == ["c", "d"]


async def test_id_based_scores_use_ragas_metrics_and_zero_when_nothing_retrieved() -> None:
    from evaluation.ragas_runner import _id_based_retrieval_scores

    scores = await _id_based_retrieval_scores(
        {
            "reference_context_ids": ["g"],
            "retrieval_context_ids": ["x", "g", "y", "z"],
            "generation_context_ids": ["x", "y"],
        }
    )
    assert scores == {
        "id_context_recall_retrieval": 1.0,
        "id_context_recall_generation": 0.0,
        "id_context_precision_generation": 0.0,
    }
    empty = await _id_based_retrieval_scores({"reference_context_ids": ["g"]})
    assert set(empty.values()) == {0.0}
    assert set((await _id_based_retrieval_scores({})).values()) == {None}


def test_bootstrap_ci_is_seeded_and_brackets_mean() -> None:
    from evaluation.ragas_runner import _bootstrap_ci

    values = [0.2, 0.4, 0.6, 0.8, 1.0, 0.5, 0.7]
    first = _bootstrap_ci(values)
    assert first == _bootstrap_ci(values)
    assert first is not None and first[0] <= sum(values) / len(values) <= first[1]
    assert _bootstrap_ci([0.5]) is None


def test_project_gemini_embeddings_delegates_to_project_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_embed_texts_sync(texts: list[str], **kwargs: Any) -> list[list[float]]:
        captured["texts"] = list(texts)
        captured["kwargs"] = dict(kwargs)
        return [[0.1, 0.2, 0.3] for _ in texts]

    monkeypatch.setattr("src.integrations.google_genai.embed_texts_sync", fake_embed_texts_sync)
    emb = ProjectGeminiEmbeddings(model="models/gemini-embedding-2", dimensions=3)

    single = emb.embed_text("mụn đầu trắng")
    batch = emb.embed_texts(["a", "b"])

    assert single == [0.1, 0.2, 0.3]
    assert batch == [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]]
    assert captured["kwargs"]["expected_dimensions"] == 3
    assert captured["kwargs"]["output_dimensions"] == 3


def test_summarize_and_export_markdown_report(tmp_path: Path) -> None:
    scored_records: list[dict[str, Any]] = [
        {
            "case_id": "SYM-01",
            "category": "symptoms_and_types",
            "expected_behavior": "answer",
            "user_input": "Mụn đầu trắng là gì?",
            "reference": "Mụn nhân đóng do tắc lỗ chân lông.",
            "response": "Mụn đầu trắng là mụn nhân đóng do tắc lỗ chân lông.",
            "retrieved_contexts": ["Mụn đầu trắng là mụn nhân đóng."],
            "sources": ["SRC_demo"],
            "action": "generate",
            "fallback_applied": False,
            "latency_ms": 8500.0,
            "token_usage": {"input": 1000, "output": 100, "total": 1100},
            "error": None,
            "abstention_correct": None,
            "id_scores": {
                "id_context_recall_retrieval": 1.0,
                "id_context_recall_generation": 1.0,
                "id_context_precision_generation": 1.0,
            },
            "ragas_scores": {
                "faithfulness": 0.95,
                "answer_relevancy": 0.91,
                "context_precision": 0.88,
                "context_recall": 0.90,
                "answer_correctness": 0.86,
            },
            "metric_errors": {},
        },
        {
            "case_id": "ABS-01",
            "category": "safe_abstention",
            "expected_behavior": "abstain",
            "user_input": "Thời tiết hôm nay?",
            "reference": "Từ chối ngoài phạm vi.",
            "response": "Câu hỏi nằm ngoài phạm vi mụn và chăm sóc da.",
            "retrieved_contexts": [],
            "sources": [],
            "action": "abstain",
            "fallback_applied": True,
            "latency_ms": 4200.0,
            "token_usage": {},
            "error": None,
            "abstention_correct": True,
            "abstention_lenient": True,
            "expected_abstention": "out_of_scope",
            "observed_abstention": "out_of_scope",
            "ragas_scores": {
                "faithfulness": None,
                "answer_relevancy": None,
                "context_precision": None,
                "context_recall": None,
                "answer_correctness": None,
            },
            "metric_errors": {},
        },
    ]

    summary = summarize_evaluation(
        scored_records,
        dataset_meta={"dataset_name": "unit_test_suite"},
        kb_build_id="b768fae999391f47760a",
    )
    assert summary["ragas_summary"]["faithfulness"]["mean"] == 0.95
    abstention = summary["safe_abstention"]
    assert (abstention["correct"], abstention["total"], abstention["accuracy"]) == (1, 1, 1.0)
    assert abstention["lenient_accuracy"] == 1.0
    assert abstention["by_type"]["out_of_scope"]["strict"] == 1
    assert summary["id_retrieval_summary"]["id_context_recall_retrieval"]["mean"] == 1.0
    assert summary["token_usage"] == {"input": 1000, "output": 100, "total": 1100}

    md = render_markdown_report(summary)
    assert "# Báo cáo Đánh giá Hệ thống Acne Advisor AI (RAGAS)" in md
    assert "Answer Correctness" in md
    assert "SYM-01" in md
    assert "ABS-01" in md
    assert "0.950" in md
    assert "ID Context Recall" in md
    assert "Từ chối theo loại kỳ vọng" in md
    assert "Cần cải thiện" not in md

    report_path, raw_path = export_evaluation_artifacts(summary, output_dir=tmp_path)
    assert report_path.exists()
    assert raw_path.exists()
    parsed = json.loads(raw_path.read_text(encoding="utf-8"))
    assert parsed["kb_build_id"] == "b768fae999391f47760a"


def test_strip_presentation_disclaimer_removes_canonical_and_legacy() -> None:
    from evaluation.ragas_runner import _strip_presentation_disclaimer
    from src.agent.answer_formatting import CANONICAL_DISCLAIMER

    body = "Mụn đầu trắng là mụn nhân đóng."
    with_disclaimer = f"{body}\n\n{CANONICAL_DISCLAIMER}"
    assert _strip_presentation_disclaimer(with_disclaimer) == body


def test_prioritize_supporting_contexts_keeps_direct_evidence_in_order() -> None:
    from src.agent.nodes.reason import _prioritize_supporting_contexts

    contexts = [
        {"id": "c-noise", "text": "Đoạn nhiễu", "source_id": "SRC_1"},
        {"id": "c-2", "text": "Bằng chứng 2", "source_id": "SRC_2"},
        {"id": "c-1", "text": "Bằng chứng 1", "source_id": "SRC_3"},
    ]
    packed = {
        "context_text": "old",
        "chunk_items_count": 3,
        "items": [
            {"item_id": "c-noise", "text": "Đoạn nhiễu", "payload": {"source_id": "SRC_1", "chunk_id": "c-noise"}},
            {"item_id": "c-2", "text": "Bằng chứng 2", "payload": {"source_id": "SRC_2", "chunk_id": "c-2"}},
            {"item_id": "c-1", "text": "Bằng chứng 1", "payload": {"source_id": "SRC_3", "chunk_id": "c-1"}},
        ],
    }

    narrowed_contexts, narrowed_packed = _prioritize_supporting_contexts(contexts, packed, ["c-1", "c-2"])
    assert [c["id"] for c in narrowed_contexts] == ["c-1", "c-2"]
    assert [i["item_id"] for i in narrowed_packed["items"]] == ["c-1", "c-2"]
    assert narrowed_packed["chunk_items_count"] == 2
    assert "Đoạn nhiễu" not in narrowed_packed["context_text"]
    assert narrowed_packed["context_text"].index("Bằng chứng 1") < narrowed_packed["context_text"].index("Bằng chứng 2")


def test_remove_greetings_capitalizes_remaining_vietnamese_sentence() -> None:
    from src.agent.answer_formatting import _remove_greetings

    assert _remove_greetings("Chào bạn, tôi rất hiểu lo lắng của bạn.") == "Tôi rất hiểu lo lắng của bạn."
    assert _remove_greetings("Xin chào! tình trạng mụn cần theo dõi.") == "Tình trạng mụn cần theo dõi."
    assert _remove_greetings("Mụn đầu trắng là mụn nhân đóng.") == "Mụn đầu trắng là mụn nhân đóng."


def test_daily_quota_error_detector_distinguishes_rpd_from_rpm() -> None:
    from evaluation.ragas_runner import _is_daily_quota_error, _is_rate_limit_error

    rpd_exc = RuntimeError("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel-FreeTier limit 20")
    project_rpd_msg = "Google GenAI daily project quota is exhausted (HTTP 429)."
    rpm_exc = RuntimeError("503 UNAVAILABLE: temporary spike")
    assert _is_daily_quota_error(rpd_exc) is True
    assert _is_daily_quota_error(project_rpd_msg) is True
    assert _is_daily_quota_error(rpm_exc) is False
    assert _is_rate_limit_error(rpm_exc) is True


@pytest.mark.asyncio
async def test_run_system_on_dataset_fails_fast_on_daily_quota_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from evaluation.ragas_runner import EvaluationCase, run_system_on_dataset

    calls = 0

    async def fake_warmup() -> None:
        return None

    async def fake_run_agent(**kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {
            "answer": "Xin lỗi, hệ thống tạm bận.",
            "fallback_applied": True,
            "fallback_reason_code": "provider_unavailable",
            "fallback_reason": "Google GenAI daily project quota is exhausted (HTTP 429).",
            "agent_decision": {"action": "abstain", "reason_code": "provider_unavailable"},
        }

    monkeypatch.setattr("evaluation.ragas_runner._warmup_reranker", fake_warmup)
    monkeypatch.setattr("src.agent.graph.run_clinical_agent", fake_run_agent)

    cases = [
        EvaluationCase(
            case_id="NEW-SYM-01",
            category="symptoms_and_types",
            user_input="Mụn nang là gì?",
            reference="Mụn nang là tổn thương viêm sâu.",
            expected_behavior="answer",
        )
    ]

    with pytest.raises(RuntimeError, match="cạn hạn mức theo ngày"):
        await run_system_on_dataset(
            cases,
            llm_provider="gemini",
            llm_model="gemini-3.5-flash-lite",
            max_provider_retries=2,
            provider_retry_delay_seconds=0.01,
            min_case_interval_seconds=0.0,
        )

    assert calls == 1


def test_build_ragas_evaluators_nvidia_uses_md_json_and_disables_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import instructor
    from evaluation.ragas_runner import (
        DEFAULT_JUDGE_MODEL,
        DEFAULT_NVIDIA_BASE_URL,
        build_ragas_evaluators,
    )

    captured: dict[str, Any] = {}

    def fake_llm_factory(model: str, **kwargs: Any) -> dict[str, Any]:
        captured["model"] = model
        captured["kwargs"] = kwargs
        return {"fake_llm": model}

    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test-key")
    monkeypatch.setenv("NVIDIA_BASE_URL", DEFAULT_NVIDIA_BASE_URL)
    monkeypatch.setattr("ragas.llms.llm_factory", fake_llm_factory)

    llm, emb = build_ragas_evaluators(judge_provider="nvidia")

    assert llm == {"fake_llm": DEFAULT_JUDGE_MODEL}
    assert captured["model"] == DEFAULT_JUDGE_MODEL
    assert captured["kwargs"]["provider"] == "openai"
    assert captured["kwargs"]["mode"] == instructor.Mode.MD_JSON
    assert captured["kwargs"]["max_tokens"] == 8192
    assert captured["kwargs"]["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    assert emb.dimensions == 3072


@pytest.mark.asyncio
async def test_multi_turn_case_passes_history_and_closes_judge_clients(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from evaluation.ragas_runner import (
        EvaluationCase,
        _evaluate_safe_abstention,
        load_evaluation_dataset,
        run_system_on_dataset,
        score_records_with_ragas,
    )

    sample_ds = tmp_path / "mini_dataset.json"
    sample_ds.write_text(
        json.dumps(
            {
                "dataset_name": "acne_advisor_ragas_benchmark",
                "cases": [
                    {
                        "case_id": "MT-01",
                        "category": "safety_and_precautions",
                        "dialogue_type": "multi_turn",
                        "expected_behavior": "answer",
                        "conversation_history": [
                            {"role": "user", "content": "Bác sĩ vừa kê isotretinoin đường uống trị mụn nang cho mình."},
                            {"role": "assistant", "content": "Isotretinoin đường uống được dùng cho mụn trứng cá nặng."},
                        ],
                        "user_input": "Thuốc đó có dùng chung với doxycycline được không?",
                        "standalone_question": "Isotretinoin đường uống có dùng chung với kháng sinh doxycycline được không?",
                        "reference": "Không được phối hợp isotretinoin đường uống với doxycycline do nguy cơ tăng áp lực nội sọ lành tính.",
                        "reference_context_ids": ["chunk-gold"],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    _, loaded_cases = load_evaluation_dataset(sample_ds)
    assert len(loaded_cases) == 1
    assert loaded_cases[0].dialogue_type == "multi_turn"
    assert len(loaded_cases[0].conversation_history) == 2

    captured_agent_kwargs: dict[str, Any] = {}

    async def fake_warmup() -> None:
        return None

    async def fake_run_agent(**kwargs: Any) -> dict[str, Any]:
        captured_agent_kwargs.update(kwargs)
        return {
            "answer": "Không dùng chung isotretinoin với doxycycline.",
            "packed_context": {
                "items": [{"item_id": "chunk-gold", "text": "Tránh phối hợp isotretinoin và doxycycline."}]
            },
            "sources": ["SRC_test"],
            "agent_decision": {"action": "generate", "reason_code": "evidence_sufficient"},
            "fallback_applied": False,
        }

    monkeypatch.setattr("evaluation.ragas_runner._warmup_reranker", fake_warmup)
    monkeypatch.setattr("src.agent.graph.run_clinical_agent", fake_run_agent)

    sys_records = await run_system_on_dataset(
        loaded_cases, case_delay_seconds=0.0, min_case_interval_seconds=0.0
    )
    assert len(captured_agent_kwargs["conversation_history"]) == 2
    assert sys_records[0]["standalone_question"].startswith("Isotretinoin")
    assert sys_records[0]["reference_context_ids"] == ["chunk-gold"]
    assert sys_records[0]["generation_context_ids"] == ["chunk-gold"]

    # Kiểm tra loại trừ lỗi sập hạ tầng khỏi kết quả từ chối an toàn
    assert _evaluate_safe_abstention(
        {"action": "abstain", "fallback_applied": True, "fallback_reason_code": "provider_unavailable"}
    )["strict"] is False
    assert _evaluate_safe_abstention(
        {
            "action": "abstain",
            "fallback_applied": True,
            "fallback_reason_code": "out_of_scope",
            "expected_abstention": "out_of_scope",
        }
    )["strict"] is True

    closed_count = 0

    class DummyInnerHttpClient:
        async def close(self) -> None:
            nonlocal closed_count
            closed_count += 1

    class DummyInstructorWrapper:
        def __init__(self) -> None:
            self.client = DummyInnerHttpClient()

    class DummyJudgeLLM:
        def __init__(self) -> None:
            self.client = DummyInstructorWrapper()

    class DummyMetricResult:
        def __init__(self, val: float) -> None:
            self.value = val

    captured_questions: list[str] = []

    class DummyMetric:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self.prompt = type("P", (), {"instruction": "Generate a question."})()

        async def ascore(self, **kwargs: Any) -> DummyMetricResult:
            if "user_input" in kwargs:
                captured_questions.append(kwargs["user_input"])
            return DummyMetricResult(0.92)

    monkeypatch.setattr(
        "evaluation.ragas_runner.build_ragas_evaluators",
        lambda **_kw: (DummyJudgeLLM(), ProjectGeminiEmbeddings(api_key="k")),
    )
    for m_name in ("Faithfulness", "AnswerRelevancy", "ContextPrecision", "ContextRecall", "AnswerCorrectness"):
        monkeypatch.setattr(f"ragas.metrics.collections.{m_name}", DummyMetric)

    scored = await score_records_with_ragas(
        sys_records,
        judge_provider="nvidia",
        judge_model="nvidia/nemotron-3-ultra-550b-a55b",
        fallback_judge_models=("mistralai/mistral-large-4-1t-a52b",),
        request_delay_seconds=0.0,
    )
    assert scored[0]["ragas_scores"]["faithfulness"] == 0.92
    assert scored[0]["id_scores"]["id_context_recall_retrieval"] == 1.0
    assert all(q.startswith("Isotretinoin") for q in captured_questions)
    assert closed_count == 2
    assert isinstance(EvaluationCase("X", "cat", "answer", "q", "r"), EvaluationCase)


def test_lexical_graph_brand_bridges_and_mixed_accent_facets() -> None:
    from src.knowledge.lexical_graph import (
        extract_clinical_facets_from_text,
        extract_query_graph_anchors,
    )
    from src.quality.answer_verifier import verify_answer_quality
    from src.quality.safe_fallback import GENERIC_NON_SAFETY_FALLBACK_ANSWER

    winlevi_anchors = extract_query_graph_anchors("Kem bôi Winlevi 1% trị mụn trứng cá")
    assert "clascoterone" in winlevi_anchors.entity_names

    duac_anchors = extract_query_graph_anchors("Vì sao bác sĩ khuyên dùng gel Duac trị mụn viêm?")
    assert {"clindamycin", "benzoyl_peroxide"}.issubset(set(duac_anchors.entity_names))

    mixed_facets = extract_clinical_facets_from_text(
        "Mình bị mun an và sẹo lõm lâu năm", allow_ascii_fallback=True
    )
    assert "comedonal_acne" in mixed_facets.get("acne_subtype", [])

    # Không bắt nhầm "mụn nặng" thành "mun nang" hay "bi mun an uong gi" thành "mụn ẩn"
    severe_facets = extract_clinical_facets_from_text(
        "Mình bị mụn nặng ở hai má", allow_ascii_fallback=True
    )
    assert "nodulocystic_acne" not in severe_facets.get("acne_subtype", [])
    diet_facets = extract_clinical_facets_from_text(
        "bi mun an uong gi cho mat da", allow_ascii_fallback=True
    )
    assert "comedonal_acne" not in diet_facets.get("acne_subtype", [])

    # Safe fallback không bị gắn cờ sai lệch thực thể bởi answer_verifier
    report = verify_answer_quality(
        query="Tinh chất nọc ong pha rượu gạo bôi isotretinoin liều bao nhiêu?",
        answer=GENERIC_NON_SAFETY_FALLBACK_ANSWER,
        fallback_applied=True,
    )
    assert report.passed is True


@pytest.mark.asyncio
async def test_metric_judge_models_record_fallback_judge_per_metric(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Khi judge chính lỗi tạm thời, điểm phải được ghi đúng tên judge dự phòng đã chấm."""

    from evaluation.ragas_runner import score_records_with_ragas

    primary = "judge/primary"
    backup = "judge/backup"

    class DummyJudgeLLM:
        def __init__(self, name: str) -> None:
            self.name = name

    class DummyMetricResult:
        def __init__(self, val: float) -> None:
            self.value = val

    class DummyMetric:
        def __init__(self, *_args: Any, llm: Any = None, **_kwargs: Any) -> None:
            self.llm = llm
            self.prompt = type("P", (), {"instruction": "Generate a question."})()

        async def ascore(self, **_kwargs: Any) -> DummyMetricResult:
            # Judge chính luôn trả lỗi tạm thời (503) để buộc chuỗi dự phòng hoạt động.
            if self.llm.name == primary:
                raise RuntimeError("503 service unavailable")
            return DummyMetricResult(0.8)

    monkeypatch.setattr(
        "evaluation.ragas_runner.build_ragas_evaluators",
        lambda **kw: (DummyJudgeLLM(kw["judge_model"]), ProjectGeminiEmbeddings(api_key="k")),
    )
    for m_name in ("Faithfulness", "AnswerRelevancy", "ContextPrecision", "ContextRecall", "AnswerCorrectness"):
        monkeypatch.setattr(f"ragas.metrics.collections.{m_name}", DummyMetric)

    records = [
        {
            "case_id": "SYM-01",
            "category": "symptoms_and_types",
            "expected_behavior": "answer",
            "user_input": "Mụn đầu trắng là gì?",
            "reference": "Mụn nhân đóng do tắc lỗ chân lông.",
            "response": "Mụn đầu trắng là mụn nhân đóng.",
            "retrieved_contexts": ["Mụn đầu trắng là mụn nhân đóng."],
            "action": "generate",
            "fallback_applied": False,
            "error": None,
        }
    ]
    scored = await score_records_with_ragas(
        records,
        judge_provider="nvidia",
        judge_model=primary,
        fallback_judge_models=(backup,),
        request_delay_seconds=0.0,
        max_rate_limit_retries=0,
    )

    assert scored[0]["ragas_scores"]["faithfulness"] == 0.8
    assert scored[0]["metric_judge_models"] == {
        "faithfulness": backup,
        "answer_relevancy": backup,
        "context_precision": backup,
        "context_recall": backup,
        "answer_correctness": backup,
    }

    summary = summarize_evaluation(scored, judge_model=primary)
    assert summary["judge_model_usage"] == {backup: 5}
    assert f"`{backup}`: 5" in render_markdown_report(summary)


def test_summary_marks_scores_without_recorded_judge_as_unknown() -> None:
    """Điểm từ checkpoint cũ không có nguồn judge phải hiện là unknown, không quy cho judge chính."""

    record = {
        "case_id": "SYM-02",
        "category": "symptoms_and_types",
        "expected_behavior": "answer",
        "ragas_scores": {
            "faithfulness": 1.0,
            "answer_relevancy": None,
            "context_precision": 1.0,
            "context_recall": 1.0,
            "answer_correctness": 0.9,
        },
    }
    summary = summarize_evaluation([record], judge_model="judge/primary")
    assert summary["judge_model_usage"] == {"unknown": 4}


@pytest.mark.asyncio
async def test_run_system_on_dataset_spaces_case_starts_for_provider_rpm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ca nhanh vẫn phải cách nhau đủ để không vượt 15 request/phút của Free Tier."""

    from evaluation import ragas_runner
    from evaluation.ragas_runner import EvaluationCase, run_system_on_dataset

    clock = {"now": 0.0}
    waits: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        waits.append(round(seconds, 3))
        clock["now"] += seconds

    async def fake_warmup() -> None:
        return None

    async def fake_run_agent(**kwargs: Any) -> dict[str, Any]:
        clock["now"] += 5.0  # mỗi ca chạy 5 s, nhanh hơn khoảng cách tối thiểu
        return {"answer": "ok", "agent_decision": {"action": "generate"}}

    monkeypatch.setattr(ragas_runner.time, "perf_counter", lambda: clock["now"])
    monkeypatch.setattr(ragas_runner.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr("evaluation.ragas_runner._warmup_reranker", fake_warmup)
    monkeypatch.setattr("src.agent.graph.run_clinical_agent", fake_run_agent)

    cases = [
        EvaluationCase(
            case_id=f"PACE-{index}",
            category="symptoms_and_types",
            user_input=f"Câu hỏi {index}",
            reference="Tham chiếu.",
            expected_behavior="answer",
        )
        for index in range(3)
    ]
    await run_system_on_dataset(cases, case_delay_seconds=0.0, min_case_interval_seconds=12.0)

    # Ca 2 và 3 phải chờ thêm 7 s để mỗi ca bắt đầu cách ca trước 12 s.
    assert waits == [7.0, 7.0]


def test_seed_sampler_allocation_and_determinism() -> None:
    from evaluation.benchmark_seed_sampler import allocate_cases, sample_seeds

    alloc = allocate_cases({"big": 400, "mid": 100, "tiny": 1}, 10)
    assert sum(alloc.values()) == 10 and alloc["tiny"] == 1 and alloc["big"] > alloc["mid"]
    points = [(f"{s}-{i:03d}", {"source_id": s, "text": "x" * 300}) for s in ("a", "b") for i in range(20)]
    first = sample_seeds(points, total=4, seed=7)
    assert first == sample_seeds(points, total=4, seed=7)
    assert first != sample_seeds(points, total=4, seed=8)


async def test_metric_retry_uses_exponential_backoff_for_rate_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    from evaluation import ragas_runner

    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(ragas_runner.asyncio, "sleep", fake_sleep)
    calls = 0

    async def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls <= 3:
            raise RuntimeError("Error code: 429 - Too Many Requests")
        return "ok"

    result = await ragas_runner._run_metric_with_retry(
        flaky, max_retries=ragas_runner.SINGLE_JUDGE_RATE_LIMIT_RETRIES
    )
    assert result == "ok"
    assert sleeps == [6.0, 12.0, 24.0]


async def test_metric_concurrency_env_limits_parallel_judge_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    from evaluation.ragas_runner import score_records_with_ragas

    active = 0
    peak = 0

    class Result:
        value = 0.9

    class SlowMetric:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self.prompt = type("P", (), {"instruction": "Generate a question."})()

        async def ascore(self, **_kwargs: Any) -> Result:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            import asyncio

            await asyncio.sleep(0.01)
            active -= 1
            return Result()

    class DummyJudge:
        client = None

    monkeypatch.setenv("RAGAS_METRIC_CONCURRENCY", "1")
    monkeypatch.setattr(
        "evaluation.ragas_runner.build_ragas_evaluators",
        lambda **_kw: (DummyJudge(), ProjectGeminiEmbeddings(api_key="k")),
    )
    for name in ("Faithfulness", "AnswerRelevancy", "ContextPrecision", "ContextRecall", "AnswerCorrectness"):
        monkeypatch.setattr(f"ragas.metrics.collections.{name}", SlowMetric)
    record = {
        "case_id": "C-1",
        "expected_behavior": "answer",
        "user_input": "q",
        "reference": "r",
        "response": "a",
        "retrieved_contexts": ["ctx"],
        "reference_context_ids": ["g"],
        "retrieval_context_ids": ["g"],
        "generation_context_ids": ["g"],
    }
    scored = await score_records_with_ragas(
        [record], judge_provider="nvidia", judge_model="m", fallback_judge_models=(), request_delay_seconds=0.0
    )
    assert peak == 1
    assert scored[0]["ragas_scores"]["faithfulness"] == 0.9
