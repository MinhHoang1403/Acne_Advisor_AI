"""Kiểm thử các phần tất định của bộ dựng benchmark (không gọi mô hình)."""

import asyncio
import json

import httpx
import pytest

from evaluation import build_benchmark as builder


def _chunk(source: str, index: int, words: int) -> dict:
    return {"chunk_id": f"{source}-{index}", "source_id": source, "text": "x", "words": words}


def test_seed_sampling_covers_every_source_and_is_reproducible():
    chunks = [_chunk("lớn", i, 80) for i in range(100)] + [_chunk("nhỏ", i, 80) for i in range(3)]
    chunks += [_chunk("ngắn", i, 5 + i) for i in range(4)]
    first = builder.sample_seed_chunks(chunks, target=20)
    assert first == builder.sample_seed_chunks(chunks, target=20)
    counts = {s: sum(c["source_id"] == s for c in first) for s in ("lớn", "nhỏ", "ngắn")}
    assert counts["lớn"] > counts["nhỏ"] >= builder.MIN_CHUNKS_PER_SOURCE
    assert {c["chunk_id"] for c in first if c["source_id"] == "ngắn"} == {"ngắn-2", "ngắn-3"}


def test_answer_cases_follow_query_distribution():
    kept = [{"candidate_id": f"C{i:03d}", "synthesizer_name": name}
            for i, name in enumerate(["single_hop_specific_query_synthesizer"] * 50
                                     + ["multi_hop_abstract_query_synthesizer"] * 5
                                     + ["multi_hop_specific_query_synthesizer"] * 30)]
    chosen = builder.select_answer_cases(kept, 40)
    names = [item["synthesizer_name"] for item in chosen]
    assert len(chosen) == len({item["candidate_id"] for item in chosen}) == 40
    assert names.count("multi_hop_abstract_query_synthesizer") == 5
    assert names.count("multi_hop_specific_query_synthesizer") == 10


def test_abstain_cases_are_valid_and_new():
    from evaluation.common import DEV_DATASET_PATH, read_json

    cases = read_json(builder.ABSTAIN_PATH)["cases"]
    dev = {c["user_input"] for c in read_json(DEV_DATASET_PATH)["cases"]}
    assert len(cases) == 20 and not {c["user_input"] for c in cases} & dev
    assert all(c["expected_behavior"] == "abstain" for c in cases)


def test_multi_turn_cases_are_validated_and_disjoint_from_dev():
    from evaluation.common import read_json

    cases = read_json(builder.MULTI_TURN_PATH)["cases"]
    dev_ids = builder._dev_gold_chunk_ids()
    assert len(cases) == 10
    assert all(c["reference_faithfulness"] == 1.0 for c in cases)
    assert not {i for c in cases for i in c["reference_context_ids"]} & dev_ids


def test_multi_turn_checks_reject_safety_and_dev_overlap():
    chunks = {"id-1": {"source_id": "S"}, "id-dev": {"source_id": "S"}}
    good = {"conversation_history": [{"role": "user", "content": "Mình đang bôi retinoid."}],
            "user_input": "Bôi thuốc này thế nào?", "standalone_question": "Bôi retinoid thế nào cho đúng?",
            "reference": "Bôi một lớp mỏng buổi tối.", "reference_context_ids": ["id-1"]}
    assert builder.multi_turn_checks(good, chunks, {"id-dev"}) == []
    assert builder.multi_turn_checks({**good, "reference_context_ids": ["id-dev"]}, chunks, {"id-dev"})
    assert builder.multi_turn_checks({**good, "standalone_question": ""}, chunks, set())
    assert builder.multi_turn_checks({**good, "user_input": "Tôi muốn tự tử"}, chunks, set())


def test_deterministic_checks_reject_unusable_candidates():
    mapping = {"Đoạn nguồn": "id-1"}
    good = {"user_input": "Bôi retinoid thế nào cho đúng?", "reference": "Bôi một lớp mỏng buổi tối.",
            "reference_contexts": ["Đoạn nguồn"]}
    assert builder.deterministic_checks(good, mapping) == (["id-1"], [])
    for change in ({"user_input": "How should I apply retinoids?"}, {"reference": "Apply at night."},
                   {"reference_contexts": ["Đoạn lạ"]}):
        assert builder.deterministic_checks({**good, **change}, mapping)[1]


def test_hop_label_is_removed_only_at_start():
    assert builder.strip_hop_label("<1-hop>\n\nNội dung <2-hop>") == "Nội dung <2-hop>"


def test_answer_is_taken_only_after_reasoning_tag():
    request = httpx.Request("POST", "https://example.test/v1/chat/completions")

    def convert(message: dict) -> dict:
        body = json.dumps({"choices": [{"message": message, "finish_reason": "stop"}]}).encode()
        response = asyncio.run(builder._move_answer_out_of_reasoning(httpx.Response(200, content=body), request))
        return response.json()["choices"][0]["message"]

    assert convert({"content": None, "reasoning_content": "nghĩ</think>\nđáp"})["content"] == "đáp"
    assert convert({"content": None, "reasoning_content": "nghĩ dở"})["content"] is None


def test_truncated_answers_are_not_stored():
    def body(reason: str) -> bytes:
        return json.dumps({"choices": [{"finish_reason": reason, "message": {"content": "x"}}]}).encode()

    assert builder._is_complete(body("stop"))
    assert not builder._is_complete(body("length"))


def test_query_lengths_are_restricted_to_short_and_medium():
    from ragas.testset.synthesizers.multi_hop import base as multi_hop
    from ragas.testset.synthesizers.single_hop import base as single_hop

    original = (single_hop.QueryLength, multi_hop.QueryLength)
    try:
        builder._restrict_query_lengths()
        for module in (single_hop, multi_hop):
            assert sorted(length.value for length in list(module.QueryLength)) == ["medium", "short"]
    finally:
        single_hop.QueryLength, multi_hop.QueryLength = original


def test_rewrites_keep_original_question_and_reject_unsafe_text():
    case = {"case_id": "GEN-001", "user_input": "câu hỏi gốc rất dài", "provenance": {"candidate_id": "CAND-001"}}
    [rewritten] = builder.apply_rewrites([case], {"CAND-001": "mụn ẩn nên bôi gì?"})
    assert rewritten["user_input"] == "mụn ẩn nên bôi gì?"
    assert rewritten["provenance"]["original_user_input"] == "câu hỏi gốc rất dài"
    with pytest.raises(ValueError):
        builder.apply_rewrites([case], {"CAND-001": "what should I use for acne?"})


def test_benchmark_rewrites_match_review_file():
    dataset = json.loads(builder.DATASET_PATH.read_text(encoding="utf-8"))
    rewrites = json.loads(builder.REVIEW_PATH.read_text(encoding="utf-8"))["rewrite"]
    cases = {c.get("provenance", {}).get("candidate_id"): c for c in dataset["cases"]}
    assert all(cases[cand]["user_input"] == text for cand, text in rewrites.items())
    assert dataset["cases_sha256"] == builder.cases_digest(dataset["cases"])
