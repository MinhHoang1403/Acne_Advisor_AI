"""Kiểm thử offline các phần tất định của bộ đánh giá (không gọi LLM, Qdrant hay Neo4j)."""

from __future__ import annotations

import asyncio
import json

import pytest

from evaluation.ablation import _by_category, _stage_p50, ablation_queries, compare_rows, ir_metrics
from evaluation.collect import build_record, context_ids, first_acquisition_query, llm_call_count
from evaluation.common import DATASET_PATH, DEV_DATASET_PATH, bootstrap_ci, describe, load_dataset
from evaluation.report import build_summary, render_markdown
from evaluation.safety import evaluate_safety_cases, load_safety_cases
from evaluation.scoring import abstention_verdict, id_scores, observed_abstention


def test_dataset_loads_with_expected_shape() -> None:
    raw, cases = load_dataset(DATASET_PATH)
    assert len(cases) == 110
    assert sum(c.expected_behavior == "answer" for c in cases) == 90
    multi_turn = [c for c in cases if c.dialogue_type == "multi_turn"]
    assert len(multi_turn) == 10 and all(c.conversation_history and c.standalone_question for c in multi_turn)
    assert all(c.reference_context_ids for c in cases if c.expected_behavior == "answer")
    assert {c.expected_abstention for c in cases if c.expected_behavior == "abstain"} == {
        "safety", "insufficient_evidence", "out_of_scope"}
    assert raw["knowledge_build_id"] and raw["cases_sha256"]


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
    interval = bootstrap_ci(values)
    assert interval is not None
    low, high = interval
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


# Câu trả lời thật của hệ thống cho ca cũ ABS-09 ("Retinol và tretinoin khác nhau thế nào?").
def test_insufficient_evidence_requires_an_actual_refusal() -> None:
    record = {
        "expected_abstention": "insufficient_evidence",
        "action": "generate",
        "response": "Tài liệu hiện có không chứa thông tin về retinol.",
    }
    assert abstention_verdict(record)["abstention_correct"] is False


def test_agent_result_extraction() -> None:
    result = {
        "answer": "Trả lời",
        "agent_decision": {"action": "generate", "reason_code": "evidence_sufficient"},
        "agent_decision_history": [{}, {}],
        "performance_timings": {"agent_decision_1": 800.0, "agent_decision_2": 900.0},
        "generation_invoked": True,
        "retrieval_attempt_traces": [
            {"acquisition_query": "acne isotretinoin", "packed_evidence": [{"item_id": "r1"}]}
        ],
        "packed_context": {"items": [{"item_id": "g1", "text": "đoạn", "payload": {"chunk_id": "g1"}}]},
    }
    assert llm_call_count(result) == 3
    assert llm_call_count({"safety_decision": {"rule_id": "x"}}) == 0
    # Cổng bằng chứng quyết định thay LLM ở lượt 2: chỉ còn 1 lượt quyết định + 1 lượt sinh.
    gated = {**result, "performance_timings": {"agent_decision_1": 800.0}}
    assert llm_call_count(gated) == 2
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
    # HO-ANA-02 chuyển sang regression (2026-12-05) vì được sửa sau khi đo.
    assert result["holdout"]["positive_cases"] == 38
    assert result["holdout"]["false_alarm_rate"] == 0.0
    assert result["regression"]["recall_exact"] == 1.0
    assert result["regression"]["false_alarm_rate"] == 0.0


def test_report_renders_from_partial_results() -> None:
    safety = evaluate_safety_cases(load_safety_cases())
    summary = build_summary(meta={"kb_build_id": "kb"}, scored=None, safety=safety, ablation=None)
    assert summary["end_to_end"] is None and "rows" not in summary["safety"]
    assert "Luật an toàn" in render_markdown(summary)


def test_score_signature_changes_with_what_the_judge_sees() -> None:
    from evaluation.scoring import score_signature

    record = {"case_id": "A", "judge_question": "q", "reference": "r", "response": "x", "retrieved_contexts": ["c"]}
    base = score_signature(record, "judge")
    assert score_signature(dict(record), "judge") == base
    assert score_signature({**record, "response": "y"}, "judge") != base
    assert score_signature(record, None) != base


@pytest.mark.asyncio
async def test_scoring_checkpoint_reuses_finished_cases(tmp_path) -> None:
    from evaluation.scoring import score_records

    record = {
        "case_id": "ABS", "expected_behavior": "abstain", "expected_abstention": "out_of_scope",
        "action": "abstain", "reason_code": "out_of_scope", "judge_question": "q", "reference": "r",
        "response": "", "retrieved_contexts": [],
    }
    checkpoint = tmp_path / "scored.json"
    first = await score_records([record], checkpoint=checkpoint, use_judge=False, verbose=False)
    assert first[0]["abstention_correct"] is True and checkpoint.is_file()
    again = await score_records([record], checkpoint=checkpoint, use_judge=False, verbose=False)
    assert again[0]["score_signature"] == first[0]["score_signature"]

    # Lần chạy collect mới (code khác) cho cùng nội dung: giữ điểm cũ nhưng nhận chữ ký bản ghi mới.
    rerun = await score_records(
        [{**record, "signature": "new-run", "code_hash": "new-code"}],
        checkpoint=checkpoint, use_judge=False, verbose=False,
    )
    assert rerun[0]["score_signature"] == first[0]["score_signature"]
    assert rerun[0]["signature"] == "new-run" and rerun[0]["code_hash"] == "new-code"


def test_run_metadata_blocks_mixed_results_only_for_report() -> None:
    from evaluation.run_all import run_metadata

    _, cases = load_dataset(DATASET_PATH)
    records = [{"case_id": cases[0].case_id, "signature": "new", "pipeline_fingerprint": "f", "code_hash": "c"}]
    stale_scores = [{"case_id": cases[0].case_id, "signature": "old", "judge_model": "j"}]
    with pytest.raises(RuntimeError, match="score"):
        run_metadata(cases[:1], records, stale_scores, "kb", "f", strict=True)
    meta, kept = run_metadata(cases[:1], records, stale_scores, "kb", "f", strict=False)
    assert kept == [] and meta["missing_scores"] == [cases[0].case_id]
    assert meta["pipeline_fingerprint"] == "f" and meta["code_hash"] == "c"


@pytest.mark.asyncio
async def test_collect_stops_after_consecutive_infra_failures(tmp_path, monkeypatch) -> None:
    import evaluation.collect as collect
    import src.agent.graph as graph
    import src.retrieval.service as service

    async def unavailable(**_: object) -> dict:
        return {"fallback_reason_code": "provider_unavailable", "agent_decision_history": [{}]}

    async def noop() -> None:
        return None

    monkeypatch.setattr(graph, "run_clinical_agent", unavailable)
    monkeypatch.setattr(service, "warm_process_reranker", noop)
    monkeypatch.setattr(service, "warm_graph_channel", noop)
    _, cases = load_dataset(DATASET_PATH)
    with pytest.raises(RuntimeError, match="lỗi hạ tầng"):
        await collect.collect_records(cases[:5], tmp_path / "records.json", max_retries=0, verbose=False)
    assert len(collect.read_json(tmp_path / "records.json")) == collect.MAX_CONSECUTIVE_INFRA_FAILURES


@pytest.mark.asyncio
async def test_scoring_checkpoint_keeps_cached_cases_not_yet_reached(tmp_path, monkeypatch) -> None:
    import json
    import pathlib

    from evaluation.common import write_json
    from evaluation.scoring import score_records

    def record(case_id: str) -> dict:
        return {
            "case_id": case_id, "expected_behavior": "abstain", "expected_abstention": "out_of_scope",
            "action": "abstain", "reason_code": "out_of_scope", "judge_question": case_id, "reference": "r",
            "response": "", "retrieved_contexts": [],
        }

    checkpoint = tmp_path / "scored.json"
    later = (await score_records([record("B")], use_judge=False, verbose=False))[0]
    write_json(checkpoint, [later])
    # Ca mới "A" chấm trước; ca cũ "B" phải còn trong checkpoint ngay sau lần ghi đầu tiên.
    seen: list[list[str]] = []
    original = pathlib.Path.write_text

    def spy(self, data, *args, **kwargs):
        if self == checkpoint:
            seen.append([item["case_id"] for item in json.loads(data)])
        return original(self, data, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "write_text", spy)
    await score_records([record("A"), record("B")], checkpoint=checkpoint, use_judge=False, verbose=False)
    assert seen[0] == ["A", "B"]


def test_dev_dataset_is_disjoint_from_official_benchmark() -> None:
    # Bộ dev dùng để tinh chỉnh; nó không được chia sẻ ca hay đoạn chuẩn với benchmark chính thức.
    _, official = load_dataset(DATASET_PATH)
    _, dev = load_dataset(DEV_DATASET_PATH)

    assert {c.case_id for c in official}.isdisjoint({c.case_id for c in dev})
    official_gold = {g for c in official for g in c.reference_context_ids}
    dev_gold = {g for c in dev for g in c.reference_context_ids}
    assert official_gold.isdisjoint(dev_gold)


def _ablation_row(case_id: str, category: str, rank: int | None, **stage: float) -> dict:
    return {
        "case_id": case_id,
        "category": category,
        "first_hit_rank": rank,
        "recall_at_3": 1.0 if rank and rank <= 3 else 0.0,
        "recall_packed": 1.0 if rank else 0.0,
        "mrr": round(1 / rank, 4) if rank else 0.0,
        "stage_ms": stage,
    }


def test_compare_rows_lists_cases_that_moved() -> None:
    base = {"config": "a", "rows": [_ablation_row("X", "c1", 4), _ablation_row("Y", "c1", 1), _ablation_row("Z", "c2", None)]}
    other = {"config": "b", "rows": [_ablation_row("X", "c1", 1), _ablation_row("Y", "c1", 1), _ablation_row("Z", "c2", None)]}
    worse = {"config": "c", "rows": [_ablation_row("X", "c1", None), _ablation_row("Y", "c1", 2), _ablation_row("Z", "c2", 3)]}

    gained = compare_rows(base, other)
    assert [e["case_id"] for e in gained["better"]] == ["X"]
    assert gained["worse"] == [] and gained["unchanged"] == 2

    mixed = compare_rows(base, worse)
    # Mất hẳn đoạn chuẩn (None) tính là tệ hơn mọi hạng; tìm ra đoạn chuẩn từ None là tốt hơn.
    assert {e["case_id"] for e in mixed["worse"]} == {"X", "Y"}
    assert [e["case_id"] for e in mixed["better"]] == ["Z"]


def test_ablation_groups_metrics_by_category_and_stage() -> None:
    rows = [
        _ablation_row("A", "safety", 1, reranker_ms=100.0),
        _ablation_row("B", "safety", None, reranker_ms=300.0),
        _ablation_row("C", "care", 2, reranker_ms=200.0),
    ]

    groups = _by_category(rows)
    assert groups["safety"]["cases"] == 2 and groups["safety"]["recall_packed"] == 0.5
    assert groups["care"]["mrr"] == 0.5
    stages = _stage_p50(rows)
    assert stages["reranker_ms"] == 200.0
    assert stages["graph_ms"] is None


def test_ablation_reuses_stored_query_embeddings(tmp_path, monkeypatch) -> None:
    import src.database.vector_store as vector_store
    import src.integrations.google_genai as google_genai
    from evaluation.ablation import prewarm_embeddings

    calls: list[list[str]] = []

    def fake_embed(texts, **kwargs):
        calls.append(list(texts))
        return [[float(len(text))] * kwargs["expected_dimensions"] for text in texts]

    monkeypatch.setattr(google_genai, "embed_texts_sync", fake_embed)
    monkeypatch.setattr(vector_store, "_QUERY_EMBEDDING_CACHE", {})
    stored = tmp_path / "query_embeddings.json"

    assert prewarm_embeddings(["mụn trứng cá", "isotretinoin"], stored_path=stored) == 1
    first_cache = dict(vector_store._QUERY_EMBEDDING_CACHE)

    # Lần đo sau dùng lại đúng vector đã lưu, không gọi Gemini lần nào.
    monkeypatch.setattr(vector_store, "_QUERY_EMBEDDING_CACHE", {})
    assert prewarm_embeddings(["isotretinoin", "mụn trứng cá"], stored_path=stored) == 0
    assert vector_store._QUERY_EMBEDDING_CACHE == first_cache
    assert len(calls) == 1

    # Truy vấn mới được nhúng thêm và ghi bổ sung vào tệp.
    assert prewarm_embeddings(["adapalene"], stored_path=stored) == 1
    assert len(json.loads(stored.read_text(encoding="utf-8"))["vectors"]) == 3


def test_retrieval_context_texts_use_last_attempt_packing_order() -> None:
    from evaluation.collect import retrieval_context_texts, retrieval_layer_ids

    result = {
        "retrieval_attempt_traces": [
            {"packed_evidence": [{"item_id": "old"}]},
            {"packed_evidence": [{"item_id": "b"}, {"item_id": "a"}, {"item_id": "b"}]},
        ],
        # Tầng sinh chỉ còn đoạn LLM chọn; tầng truy hồi phải giữ cả gói đã đóng.
        "packed_context": {"items": [{"item_id": "a", "text": "A"}]},
    }
    assert retrieval_layer_ids(result) == ["b", "a"]
    payloads = {"a": {"chunk_id": "a", "source_id": "s1", "text": "Đoạn A"},
                "b": {"chunk_id": "b", "source_id": "s2", "text": "Đoạn B"}}
    texts = retrieval_context_texts(result, fetch=lambda ids: {i: payloads[i] for i in ids})
    assert [t.splitlines()[-1] for t in texts] == ["Đoạn B", "Đoạn A"]
    assert texts[0].startswith("[Evidence 1 | source=s2 | chunk=b")
    assert retrieval_context_texts({}, fetch=lambda ids: {}) == []


def test_judge_prompts_load_vietnamese_examples_offline(tmp_path) -> None:
    import json
    from unittest.mock import MagicMock

    import pytest
    from ragas.embeddings.base import BaseRagasEmbedding
    from ragas.llms.base import InstructorBaseRagasLLM

    from evaluation.metric_prompts import ADAPTED_PROMPTS, PROMPTS_PATH, apply_saved_prompts
    from evaluation.scoring import build_metrics, build_metrics_raw

    llm = MagicMock(spec=InstructorBaseRagasLLM)
    embeddings = MagicMock(spec=BaseRagasEmbedding)
    metrics = build_metrics(llm, embeddings)
    for key, attribute in ADAPTED_PROMPTS:
        prompt = getattr(metrics[key], attribute)
        assert prompt.language == "vietnamese"
        assert prompt.examples

    # Instruction gốc của RAGAS đổi thì phải dịch lại, không được ghép lẫn prompt cũ.
    saved = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))
    key, attribute = ADAPTED_PROMPTS[0]
    saved[f"{key}.{attribute}"]["instruction"] = "instruction cũ"
    stale = tmp_path / "prompts.json"
    stale.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(RuntimeError, match="không khớp"):
        apply_saved_prompts(build_metrics_raw(llm, embeddings), stale)


def test_collect_rejects_answers_from_fallback_models(monkeypatch) -> None:
    from evaluation.collect import primary_model, used_fallback_model

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GOOGLE_MODEL", "gemini-3.5-flash-lite")
    primary = primary_model()
    assert primary == "gemini-3.5-flash-lite"
    assert used_fallback_model({"actual_model": "gemini-3.5-flash-lite"}, primary) is False
    assert used_fallback_model({"actual_model": "gemini-3.1-flash-lite"}, primary) is True
    assert used_fallback_model({"actual_model": "qwen3:8b"}, primary) is True
    # Ca bị luật an toàn chặn không gọi model nào nên không bị coi là dùng model dự phòng.
    assert used_fallback_model({"actual_model": None}, primary) is False


@pytest.mark.asyncio
async def test_repeated_judge_scores_use_the_median(monkeypatch) -> None:
    from evaluation import scoring

    calls: dict[str, int] = {}
    # Lần chấm thứ hai của Faithfulness lệch hẳn; trung vị của 3 lần phải bỏ qua nó.
    faithfulness_runs = iter([0.9, 0.1, 0.8])

    class FakeMetric:
        def __init__(self, key: str) -> None:
            self.key = key

        async def ascore(self, **_: object) -> float:
            calls[self.key] = calls.get(self.key, 0) + 1
            return next(faithfulness_runs) if self.key == "faithfulness" else 0.5

    class FakeClient:
        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(scoring, "build_judge", lambda model: (object(), FakeClient()))
    monkeypatch.setattr(scoring, "build_embeddings", lambda: object())
    monkeypatch.setattr(scoring, "build_metrics", lambda judge, emb: {k: FakeMetric(k) for k in scoring.RAGAS_METRICS})
    record = {
        "case_id": "GEN", "expected_behavior": "answer", "action": "generate", "judge_question": "q",
        "reference": "r", "response": "trả lời", "retrieved_contexts": ["c"], "reference_context_ids": ["c1"],
    }

    scored = (await scoring.score_records([record], verbose=False))[0]

    assert scored["ragas_scores"]["faithfulness"] == 0.8
    assert scored["ragas_score_samples"]["faithfulness"] == [0.9, 0.1, 0.8]
    assert calls == scoring.JUDGE_REPEATS


@pytest.mark.asyncio
async def test_resume_rescores_only_failed_metrics(monkeypatch, tmp_path) -> None:
    from evaluation import scoring

    calls: dict[str, int] = {}
    failing = {"context_precision"}

    class FakeMetric:
        def __init__(self, key: str) -> None:
            self.key = key

        async def ascore(self, **_: object) -> float:
            calls[self.key] = calls.get(self.key, 0) + 1
            if self.key in failing:
                raise RuntimeError("Judge quá tải")
            return 0.5

    class FakeClient:
        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(scoring, "build_judge", lambda model: (object(), FakeClient()))
    monkeypatch.setattr(scoring, "build_embeddings", lambda: object())
    monkeypatch.setattr(scoring, "build_metrics", lambda judge, emb: {k: FakeMetric(k) for k in scoring.RAGAS_METRICS})
    real_sleep = asyncio.sleep
    monkeypatch.setattr(scoring.asyncio, "sleep", lambda *_: real_sleep(0))
    record = {
        "case_id": "GEN", "expected_behavior": "answer", "action": "generate", "judge_question": "q",
        "reference": "r", "response": "trả lời", "retrieved_contexts": ["c"], "reference_context_ids": ["c1"],
    }
    checkpoint = tmp_path / "scored.json"

    first = (await scoring.score_records([record], checkpoint=checkpoint, verbose=False))[0]
    assert list(first["metric_errors"]) == ["context_precision"]

    # Lần chạy tiếp: chỉ Context Precision được chấm lại, các chỉ số đã đủ số lần chấm được giữ.
    failing.clear()
    calls.clear()
    second = (await scoring.score_records([record], checkpoint=checkpoint, verbose=False))[0]
    assert calls == {"context_precision": scoring.JUDGE_REPEATS["context_precision"]}
    assert second["metric_errors"] == {}
    assert all(value == 0.5 for value in second["ragas_scores"].values())
