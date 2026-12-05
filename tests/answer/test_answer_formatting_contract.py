from __future__ import annotations

import pytest

from src.agent.answer_formatting import (
    ANSWER_FORMATTING_CONTRACT_VERSION,
    CANONICAL_DISCLAIMER,
    answer_format_instruction_for_question,
    finalize_answer_presentation,
    normalize_answer_markdown,
    should_include_medical_disclaimer,
)
from src.agent.nodes.respond import finalize_response_node
from src.agent.prompts.medical_answer import MEDICAL_RAG_SYSTEM_PROMPT


def test_formatting_contract_version_and_comparison_shape_are_current() -> None:
    instruction = answer_format_instruction_for_question("A và B khác nhau thế nào?")
    assert (
        ANSWER_FORMATTING_CONTRACT_VERSION
        == "bounded_list_and_terminal_qualifier_formatting"
    )
    assert "đối chiếu" in instruction
    assert "evidence" in instruction


@pytest.mark.parametrize(
    "question",
    [
        "Adapalene có tốt hơn benzoyl peroxide không?",
        "Thuốc nào tác dụng nhanh hơn?",
        "Loại nào hiệu quả hơn và ít kích ứng hơn?",
    ],
)
def test_comparative_language_activates_comparison_profile(question: str) -> None:
    instruction = answer_format_instruction_for_question(question)
    assert "đối chiếu" in instruction
    assert "evidence" in instruction


def test_inserted_medication_modifier_still_requires_disclaimer_once() -> None:
    question = "Tôi có nên tăng thêm số lần bôi adapalene mỗi tuần không?"
    answer = finalize_answer_presentation("Nội dung từ evidence.", user_question=question)
    assert should_include_medical_disclaimer(question) is True
    assert answer.count(CANONICAL_DISCLAIMER) == 1


def test_smoke_case_three_is_medication_management_with_one_disclaimer() -> None:
    question = (
        "Da tôi đang bong và khô khi dùng adapalene, tôi có nên tăng lên bôi 2 lần "
        "mỗi ngày để nhanh hết mụn không?"
    )
    answer = finalize_answer_presentation("Nội dung từ evidence.", user_question=question)
    assert should_include_medical_disclaimer(question) is True
    assert answer.count(CANONICAL_DISCLAIMER) == 1


@pytest.mark.parametrize(
    "question",
    [
        "Tôi có thể bôi tretinoin cùng benzoyl peroxide vào buổi tối không?",
        "Tôi nên dùng tazarotene thế nào?",
        "Tôi có nên giảm tần suất dùng azelaic acid không?",
    ],
)
def test_supported_medication_management_adds_one_disclaimer(question: str) -> None:
    answer = finalize_answer_presentation("Nội dung từ evidence.", user_question=question)
    assert should_include_medical_disclaimer(question) is True
    assert answer.count(CANONICAL_DISCLAIMER) == 1


def test_smoke_case_eleven_activates_comparison_without_claiming_superiority() -> None:
    instruction = answer_format_instruction_for_question(
        "Adapalene có tốt hơn tretinoin không? Thuốc nào trị mụn nhanh hơn?"
    )
    assert "đối chiếu" in instruction
    assert "evidence" in instruction


def test_direct_definition_instruction_is_short_without_forcing_a_list() -> None:
    instruction = answer_format_instruction_for_question("Mụn đầu đen là gì?")

    assert "tối đa hai đoạn ngắn" in instruction
    assert "không tự tạo danh sách" in instruction


def test_exact_count_truncates_existing_bullets_without_inventing_content() -> None:
    answer = finalize_answer_presentation(
        "- Ý A\n- Ý B\n- Ý C\n- Ý D",
        user_question="Liệt kê đúng 3 ý.",
    )
    assert [line for line in answer.splitlines() if line.startswith("- ")] == [
        "- Ý A",
        "- Ý B",
        "- Ý C",
    ]


def test_exact_count_removes_extra_item_continuation_as_one_block() -> None:
    answer = finalize_answer_presentation(
        "- Ý A\n  qualifier A\n- Ý B\n  qualifier B\n- Ý C\n  must not attach to B",
        user_question="Liệt kê đúng 2 ý.",
    )

    assert "qualifier A" in answer
    assert "qualifier B" in answer
    assert "must not attach to B" not in answer


def test_formatter_preserves_incomplete_terminal_medical_qualifier() -> None:
    qualifier = "Không dùng đơn trị liệu vì nguy cơ kháng thuốc và"
    answer = finalize_answer_presentation(
        f"Khuyến nghị có điều kiện.\n\n{qualifier}",
        user_question="Khuyến nghị dùng thuốc thế nào?",
        add_disclaimer=False,
    )

    assert qualifier in answer


def test_markdown_cleanup_repairs_surface_form_only() -> None:
    cleaned = normalize_answer_markdown("  **Mục**  \n\n\nNội dung kiểm soát.  ")
    assert cleaned == "**Mục**\n\nNội dung kiểm soát."


@pytest.mark.asyncio
async def test_finalize_preserves_short_valid_model_answer() -> None:
    draft = "Model trả lời ngắn từ evidence."
    result = await finalize_response_node(
        {"user_question": "Câu hỏi?", "draft_answer": draft, "is_in_domain": True}
    )
    assert result["final_answer"].startswith(draft)
    assert CANONICAL_DISCLAIMER not in result["final_answer"]


@pytest.mark.asyncio
async def test_presentation_uses_original_question_instead_of_retrieval_rewrite() -> None:
    result = await finalize_response_node(
        {
            "user_question": "Tôi có nên tăng số lần bôi adapalene không?",
            "normalized_question": "Tôi có nên tăng số lần bôi adapalene không?",
            "standalone_question": "adapalene topical frequency evidence",
            "retrieval_query": "adapalene topical frequency evidence",
            "draft_answer": "Nội dung từ evidence.",
        }
    )

    assert result["final_answer"].count(CANONICAL_DISCLAIMER) == 1


def test_medical_prompt_requires_natural_proportional_answers_without_source_narration() -> None:
    prompt = MEDICAL_RAG_SYSTEM_PROMPT

    assert "tiếng Việt tự nhiên" in prompt
    assert "Câu đầu tiên trả lời thẳng vào điều được hỏi" in prompt
    assert "Bám đúng các điều kiện trong câu hỏi" in prompt
    assert "câu hỏi đơn giản thường chỉ cần 2–4 câu" in prompt
    assert 'không mở đầu hoặc lặp lại "Theo tài liệu..."' in prompt
    assert "không tự thêm nồng độ, liều, lịch dùng, thời gian, tổng liều" in prompt
    assert "không chẩn đoán, chọn điều trị cho người dùng, kê đơn" in prompt


@pytest.mark.asyncio
async def test_normal_and_cached_informational_answers_receive_no_generic_disclaimer() -> None:
    generated = await finalize_response_node(
        {"user_question": "Mụn là gì?", "draft_answer": "Câu trả lời ngắn."}
    )
    cached = await finalize_response_node(
        {
            "user_question": "Mụn là gì?",
            "cache_hit": True,
            "cached_answer": f"Câu trả lời đã lưu.\n\n{CANONICAL_DISCLAIMER}",
        }
    )

    assert CANONICAL_DISCLAIMER not in generated["final_answer"]
    assert CANONICAL_DISCLAIMER not in cached["final_answer"]


@pytest.mark.asyncio
async def test_emergency_receives_disclaimer_after_action_and_safe_fallback_does_not() -> None:
    emergency = await finalize_response_node(
        {
            "user_question": "Tôi khó thở.",
            "draft_answer": "Hãy gọi cấp cứu ngay.",
            "safety_severity": "emergency",
        }
    )
    fallback = await finalize_response_node(
        {
            "user_question": "Mụn là gì?",
            "draft_answer": "Mình chưa có đủ thông tin đáng tin cậy.",
            "fallback_applied": True,
            "fallback_type": "insufficient_context",
        }
    )

    assert emergency["final_answer"].startswith("Hãy gọi cấp cứu ngay.")
    assert emergency["final_answer"].count(CANONICAL_DISCLAIMER) == 1
    assert CANONICAL_DISCLAIMER not in fallback["final_answer"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "question",
    [
        "Thuốc nào có thể trị mụn trứng cá?",
        "Tôi nên dùng thuốc trị mụn thế nào?",
        "Có nên tăng liều thuốc trị mụn không?",
        "Tôi nên bôi thuốc trị mụn thế nào?",
    ],
)
async def test_explicit_medication_advice_receives_one_canonical_disclaimer(
    question: str,
) -> None:
    result = await finalize_response_node(
        {"user_question": question, "draft_answer": "Thông tin điều trị khái quát."}
    )

    assert result["final_answer"].count(CANONICAL_DISCLAIMER) == 1


@pytest.mark.parametrize(
    "question",
    [
        "Tôi nên dùng adapalene thế nào?",
        "Adapalene dùng thế nào?",
        "Bôi benzoyl peroxide ra sao?",
        "Có nên tự dùng isotretinoin không?",
        "Uống doxycycline bao lâu?",
    ],
)
def test_named_treatment_management_questions_require_disclaimer(question: str) -> None:
    assert should_include_medical_disclaimer(question) is True


@pytest.mark.parametrize(
    "question",
    [
        "Mụn đầu đen là gì?",
        "Mụn viêm là gì?",
        "Da dầu có gây mụn không?",
        "Điều trị mụn đầu đen thế nào?",
        "Chăm sóc mụn viêm thế nào?",
        "Có nên dùng sữa rửa mặt này không?",
        "Nên dùng kem dưỡng nào cho da mụn?",
        "Adapalene là gì?",
        "Adapalene dùng để làm gì?",
        "Nên dùng kem dưỡng nào?",
        "Chăm sóc mụn thế nào?",
    ],
)
def test_ordinary_information_does_not_require_generic_disclaimer(question: str) -> None:
    assert should_include_medical_disclaimer(question) is False


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Tài liệu hiện có chưa đủ để trả lời câu hỏi này.", False),
        ("Tôi nên dùng thuốc trị mụn thế nào?", True),
    ],
)
def test_fallback_disclaimer_depends_on_underlying_question(
    question: str,
    expected: bool,
) -> None:
    assert (
        should_include_medical_disclaimer(question, fallback_type="safe_fallback")
        is expected
    )


def test_question_echo_is_removed_without_rewriting_medical_meaning() -> None:
    answer = finalize_answer_presentation(
        "Câu hỏi: Da mụn là gì?\nNội dung từ model.",
        user_question="Da mụn là gì?",
    )
    assert answer == "Nội dung từ model."


def test_duplicate_heading_and_disclaimer_cleanup_is_idempotent() -> None:
    draft = (
        "**Lưu ý**\nA\n\n**Lưu ý**\nB\n\n"
        "Thông tin mang tính tham khảo và không thay thế chẩn đoán của bác sĩ.\n\n"
        "Thông tin mang tính tham khảo và không thay thế chẩn đoán của bác sĩ."
    )
    once = finalize_answer_presentation(draft, user_question="Câu hỏi?")
    twice = finalize_answer_presentation(once, user_question="Câu hỏi?")
    assert once == twice
    assert once.count("Thông tin mang tính tham khảo") <= 1


def test_terminal_generic_boilerplate_is_removed_but_specific_safety_action_remains() -> None:
    generic = finalize_answer_presentation(
        "Nội dung từ evidence.\n\nBạn nên tham khảo bác sĩ da liễu để được tư vấn phác đồ phù hợp.",
        user_question="Adapalene dùng để làm gì?",
    )
    safety = finalize_answer_presentation(
        "Ngừng thuốc và liên hệ nhân viên y tế nếu bạn khó thở.",
        user_question="Tôi khó thở sau khi bôi thuốc.",
        severity="emergency",
    )
    assert generic == "Nội dung từ evidence."
    assert safety.startswith("Ngừng thuốc và liên hệ nhân viên y tế")
    assert safety.count(CANONICAL_DISCLAIMER) == 1


def test_terminal_markdown_artifacts_are_removed_without_touching_valid_bold() -> None:
    cleaned = normalize_answer_markdown("**Lưu ý**\n\nNội dung hợp lệ. **\n*.")
    assert cleaned == "**Lưu ý**\n\nNội dung hợp lệ."
