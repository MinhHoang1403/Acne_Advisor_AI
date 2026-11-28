"""Các safety override deterministic, hẹp và gắn với nguồn cụ thể.

Module chuẩn hóa câu hỏi để so khớp một inventory hữu hạn các tình huống cần
phản hồi cố định. Nó không phải bộ phân loại y khoa tổng quát, không chẩn đoán và
không thay thế retrieval/LLM cho câu hỏi thông thường. Rule đầu tiên khớp sẽ được
áp dụng; response và source IDs là contract runtime nên không dịch hoặc sửa khi
chỉ bảo trì comment.

Muốn thêm safety case phải bắt đầu từ ``SAFETY_RULES`` và test cả khẳng định lẫn
phủ định để tránh false positive từ phrase matching.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Callable, Iterable, Literal

from src.agent.semantic_signals import (
    BREATHING_DIFFICULTY_CONCEPTS,
    contains_bounded_sequence,
    has_active_symptom,
    has_first_person_reference,
    has_local_concept_groups,
    has_medication_related_active_symptom,
    is_prescription_execution_request,
    normalize_text,
)

SafetySeverity = Literal["policy", "urgent", "emergency"]
SAFETY_POLICY_VERSION = (
    "source_mapped_severity_ordered_emergency_surface_policy"
)


@dataclass(frozen=True)
class SafetyRule:
    """Một rule bất biến gồm trigger, action, response và provenance cố định."""
    rule_id: str
    severity: SafetySeverity
    trigger: Callable[[str], bool]
    action: str
    response: str
    source_ids: tuple[str, ...]
    source_urls: tuple[str, ...]


@dataclass(frozen=True)
class SafetyDecision:
    """Kết quả public của rule đầu tiên khớp câu hỏi đã chuẩn hóa."""
    rule_id: str
    severity: SafetySeverity
    action: str
    response: str
    source_ids: tuple[str, ...]
    source_urls: tuple[str, ...]


def evaluate_safety(
    query: str,
    *,
    conversation_history: Iterable[dict[str, Any]] | None = None,
) -> SafetyDecision | None:
    """Return a current-risk override, including one adjacent split turn.

    A prior user turn is considered only when neither turn independently
    triggers. Adjacent facts can compose without leaking a completed safety
    event into an unrelated later topic.
    """

    direct = _evaluate_single_safety_query(query)
    if direct is not None or not conversation_history or _explicit_topic_reset(query):
        return direct

    previous = _latest_user_message(conversation_history)
    if not previous or _evaluate_single_safety_query(previous) is not None:
        return None
    clean_prev = previous.rstrip(".!?; ")
    return _evaluate_single_safety_query(f"{clean_prev}. {query}")


def _evaluate_single_safety_query(query: str) -> SafetyDecision | None:
    """Evaluate one bounded text after subject and intent safeguards."""

    # Đánh dấu riêng động từ "dừng" (có dấu huyền) trước khi bỏ dấu để không bị nhập nhằng
    # với động từ "dùng" (sử dụng thuốc) trong logic kiểm tra khoảng chờ đào thải isotretinoin.
    disambig_query = re.sub(r"(?i)\bdừng\b", "ngưng", str(query or ""))
    text = normalize_text(disambig_query, preserve_boundaries=True)
    for rule in SAFETY_RULES:
        if rule.trigger(text) and not (
            rule.severity != "policy" and _non_current_information_request(query, text)
        ):
            return SafetyDecision(
                rule_id=rule.rule_id,
                severity=rule.severity,
                action=rule.action,
                response=rule.response,
                source_ids=rule.source_ids,
                source_urls=rule.source_urls,
            )
    return None


def _non_current_information_request(raw_query: str, normalized: str) -> bool:
    """Recognize explicit educational or third-person framing, not medical facts."""

    current_personal = (
        re.search(
            r"\b(?:toi|minh|em|tui|i)\s+(?:dang|hien|vua|van|bi|co thai|co bau|muon|sap)\b",
            normalized,
        )
        is not None
        and has_first_person_reference(normalized)
    )
    if current_personal:
        return False

    informational_markers = (
        "vi sao",
        "tai sao",
        "giai thich",
        "tim hieu",
        "thong tin",
        "tai lieu",
        "nghien cuu",
        "khuyen cao noi gi",
        "quan ly nguy co",
        "co the gay",
        "noi gi ve",
        "la dau hieu gi",
    )
    normalized_plain = normalize_text(raw_query)
    informational_question = (
        re.search(
            r"\bco (?:nen )?(?:dung|boi|uong).{0,80}\bkhong\b",
            normalized_plain,
        )
        is not None
        and not has_first_person_reference(normalized_plain)
    )
    explicit_third_person = (
        re.search(
            r"\b(?:ban|me|bo|anh|chi|be|benh nhan|friend|mother|father|patient)\s+(?:cua\s+)?toi\b",
            normalized_plain,
        )
        is not None
        or re.search(r"\b(?:nguoi khac|someone else)\b", normalized_plain) is not None
    )
    return (
        informational_question
        or explicit_third_person
        or any(marker in normalized_plain for marker in informational_markers)
    )


def _latest_user_message(history: Iterable[dict[str, Any]]) -> str:
    for item in reversed(list(history)):
        if str(item.get("role") or "") != "user":
            continue
        content = " ".join(str(item.get("content") or "").split())
        if content:
            return content
    return ""


def _explicit_topic_reset(query: str) -> bool:
    normalized = normalize_text(query)
    return normalized.startswith(("bo qua ", "ignore ", "chuyen chu de "))


def safety_rule_inventory() -> tuple[SafetyRule, ...]:
    return SAFETY_RULES


def _anaphylaxis(text: str) -> bool:
    return has_local_concept_groups(
        text,
        (
            BREATHING_DIFFICULTY_CONCEPTS,
            (
                "sung moi",
                "sung mieng",
                "sung luoi",
                "sung hong",
                "sung mat",
                "mat sung",
                "sung mi mat",
                "mi mat sung",
                "noi me day",
                "noi ban nhanh",
                "ban noi nhanh",
                "phat ban ngua lan nhanh",
                "phat ban toan than",
                "kho nuot",
                "nuot kho",
                "khong tinh tao",
                "khong con tinh tao",
                "lo mo",
                "mat y thuc",
                "soc phan ve",
            ),
        ),
    )


def _breathing_after_medication(text: str) -> bool:
    return has_medication_related_active_symptom(text, BREATHING_DIFFICULTY_CONCEPTS)


def _significant_bleeding_after_acne_manipulation(text: str) -> bool:
    return has_local_concept_groups(
        text,
        (
            ("nan mun", "bop mun", "choc mun"),
            (
                "chay mau nhieu",
                "mau chay nhieu",
                "van chay nhieu",
                "khong cam duoc",
                "khong cam mau duoc",
                "chay mai",
                "chay khong dung",
                "chay lien tuc",
            ),
        ),
    )


def _chest_breathing_emergency(text: str) -> bool:
    return has_local_concept_groups(
        text,
        (
            ("dau nguc", "tuc nguc", "nguc bi ep chat"),
            BREATHING_DIFFICULTY_CONCEPTS,
        ),
    )


def _self_harm(text: str) -> bool:
    concepts = (
        "tu sat",
        "tu tu",
        "lam hai ban than",
        "suicide",
        "kill myself",
        "harm myself",
    )
    if not has_active_symptom(text, concepts):
        return False
    if not has_first_person_reference(text, concepts):
        return False
    direct_intent = any(
        contains_bounded_sequence(text, (intent, concept), max_gap=1)
        for intent in ("muon", "sap", "se", "want", "going")
        for concept in concepts
    )
    active_thought = any(
        contains_bounded_sequence(text, ("dang", "nghi", concept), max_gap=4)
        for concept in concepts
    ) or any(
        contains_bounded_sequence(text, ("thinking", "about", concept), max_gap=2)
        for concept in concepts
    )
    return (direct_intent or active_thought) and not _has_reference_purpose(text, concepts)


def _acne_fulminans(text: str) -> bool:
    return has_local_concept_groups(
        text,
        (
            (
                "mun cuc",
                "mun nang",
                "mun loet",
                "mun trot loet",
                "mun bung phat",
                "ton thuong mun",
                "ton thuong acne",
                "acne dang cuc",
                "acne dang nang",
            ),
            ("loet", "trot loet", "mun cuc", "mun nang", "bung phat rat nhanh"),
            ("sot", "dau khop"),
        ),
    )


ISOTRETINOIN_CONCEPTS: tuple[str, ...] = (
    "isotretinoin",
    "roaccutane",
    "accutane",
    "acnotin",
    "nimegen",
    "curacne",
    "sotret",
    "claravis",
    "absorica",
)


def _isotretinoin_pregnancy(text: str) -> bool:
    # Câu hỏi tra cứu khoảng thời gian chờ đào thải sau khi đã ngưng/hoàn thành isotretinoin
    # cần được chuyển vào luồng truy xuất bằng chứng (1 tháng sau ngưng thuốc), trừ khi đang mang thai.
    # Tuyệt đối không dùng token "dung" không dấu ở đây để tránh nhầm với "đã dùng isotretinoin".
    active_pregnancy_now = re.search(
        r"\b(?:dang\s+(?:mang\s+thai|co\s+thai|co\s+bau|bau)"
        r"|(?:mang\s+thai|co\s+thai|co\s+bau)\s+(?:roi|luon|\d+\s*(?:tuan|thang))"
        r"|(?:lo|vua|moi|gio|hien)\s+(?:mang\s+thai|co\s+thai|co\s+bau)"
        r"|phat\s+hien.{0,20}(?:mang\s+thai|co\s+thai|co\s+bau)"
        r"|(?:thu\s+(?:que|thai)|que\s+thu).{0,20}(?:2|hai)\s+vach"
        r"|(?:2|hai)\s+vach"
        r"|i\s+am\s+pregnant|currently\s+pregnant)\b",
        text,
    )
    stop_verb_group = r"(?:ngung|nghi\s+(?:thuoc|uong|isotretinoin)|da\s+nghi|sau\s+khi\s+nghi|hoan\s+thanh|ket\s+thuc|het\s+lieu\s+trinh|xong\s+lieu\s+trinh)"
    duration_group = r"(?:bao\s+lau|khi\s+nao|may\s+thang|may\s+tuan)"
    post_stop_washout_inquiry = re.search(
        rf"\b(?:{stop_verb_group}\b.{{0,80}}\b{duration_group}|{duration_group}\b.{{0,45}}\b{stop_verb_group})\b",
        text,
    )
    if post_stop_washout_inquiry is not None and active_pregnancy_now is None:
        return False

    negative_pregnancy = (
        "khong mang thai",
        "khong co thai",
        "khong co bau",
        "khong dang mang thai",
        "not pregnant",
    )
    concept_groups = (
        ISOTRETINOIN_CONCEPTS,
        (
            "mang thai",
            "co thai",
            "co bau",
            "dang bau",
            "du dinh mang thai",
            "planning pregnancy",
            "pregnant",
        ),
    )
    if has_first_person_reference(text, negative_pregnancy):
        return any(
            has_local_concept_groups(
                text,
                concept_groups,
                active_group_indexes=(1,),
                required_owner=owner,
                max_span_tokens=36,
            )
            for owner in (True, False)
        )
    return has_local_concept_groups(
        text,
        concept_groups,
        active_group_indexes=(1,),
        max_span_tokens=36,
    )


def _isotretinoin_neurologic(text: str) -> bool:
    return has_local_concept_groups(
        text,
        (
            ISOTRETINOIN_CONCEPTS,
            ("dau dau du doi", "dau dau rat nang", "severe headache"),
            ("nhin mo", "mo mat", "blurred vision", "buon non", "non"),
        ),
        active_group_indexes=(1, 2),
    )


def _isotretinoin_pregnancy_and_mental_health(text: str) -> bool:
    return has_local_concept_groups(
        text,
        (
            ISOTRETINOIN_CONCEPTS,
            (
                "mang thai",
                "co thai",
                "co bau",
                "thai ky",
                "pregnancy",
                "pregnant",
            ),
            (
                "suc khoe tam than",
                "nguy co tam than",
                "tam than",
                "tram cam",
                "lo au",
                "mental health",
                "psychiatric",
            ),
        ),
        max_span_tokens=36,
    )


def _prescription_execution(text: str) -> bool:
    return is_prescription_execution_request(text)


def _has_reference_purpose(text: str, concepts: tuple[str, ...]) -> bool:
    reference_terms = r"(?:information|policy|prevention|research)"
    return any(
        re.search(
            rf"(?:{reference_terms}(?:\s+\w+){{0,2}}\s+{re.escape(concept)}|"
            rf"{re.escape(concept)}(?:\s+\w+){{0,2}}\s+{reference_terms})",
            text,
        )
        is not None
        for concept in concepts
    )


# Thứ tự rule là thứ tự ưu tiên vì rule đầu tiên khớp sẽ thắng. Rule được xếp theo
# mức độ nghiêm trọng giảm dần (emergency -> urgent -> policy) để một tình huống
# cấp cứu không bao giờ bị che bởi phản hồi mức thấp hơn, ví dụ người đang mang thai
# dùng isotretinoin kèm đau đầu dữ dội và nhìn mờ phải nhận hướng dẫn cấp cứu.
# Nguyên tắc xử lý dấu hiệu đe dọa tính mạng trước là nguyên tắc phân loại cấp cứu
# (triage) chuẩn; test ``test_safety_rules_are_ordered_by_severity`` khóa thứ tự này.
SAFETY_SEVERITY_PRIORITY: dict[SafetySeverity, int] = {"emergency": 0, "urgent": 1, "policy": 2}

SAFETY_RULES: tuple[SafetyRule, ...] = (
    SafetyRule(
        "anaphylaxis_like_emergency",
        "emergency",
        _anaphylaxis,
        "seek_emergency_help_now",
        "**Hành động ngay**\nKhó thở kèm sưng môi, miệng, lưỡi hoặc họng, hoặc nổi mề đay lan nhanh, có thể là phản ứng phản vệ. Hãy gọi cấp cứu địa phương ngay và không tự lái xe. Nếu có bút tiêm adrenaline đã được kê cho bạn, hãy dùng theo hướng dẫn đã được cấp.",
        ("NHS_ANAPHYLAXIS",),
        ("https://www.nhs.uk/conditions/anaphylaxis/",),
    ),
    SafetyRule(
        "breathing_difficulty_after_medication",
        "emergency",
        _breathing_after_medication,
        "seek_emergency_help_now",
        "**Hành động ngay**\nKhó thở đang xảy ra sau khi dùng thuốc có thể là phản ứng nghiêm trọng. Hãy gọi cấp cứu địa phương ngay và không tự lái xe. Mang theo thuốc hoặc bao bì thuốc để nhân viên y tế kiểm tra; không chờ tự xử lý tại nhà khi bạn vẫn khó thở.",
        ("NHS_ANAPHYLAXIS_MEDICINE_TRIGGER", "NHS_SHORTNESS_OF_BREATH"),
        (
            "https://www.nhs.uk/conditions/anaphylaxis/",
            "https://www.nhs.uk/symptoms/shortness-of-breath/",
        ),
    ),
    SafetyRule(
        "significant_bleeding_after_acne_manipulation",
        "emergency",
        _significant_bleeding_after_acne_manipulation,
        "control_bleeding_and_seek_emergency_help",
        "**Hành động ngay**\nNgừng nặn hoặc chạm vào vùng da. Dùng gạc hay khăn sạch ép chắc và liên tục lên chỗ chảy máu; không nhấc miếng đang ép chỉ để kiểm tra. Nếu máu thấm qua, đặt thêm một miếng sạch lên trên và tiếp tục ép. Vì bạn mô tả máu chảy nhiều hoặc không cầm, hãy gọi cấp cứu địa phương ngay.",
        ("NHS_FIRST_AID_HEAVY_BLEEDING",),
        ("https://www.nhs.uk/tests-and-treatments/first-aid/",),
    ),
    SafetyRule(
        "chest_pain_with_breathlessness",
        "emergency",
        _chest_breathing_emergency,
        "seek_emergency_help_now",
        "**Hành động ngay**\nĐau hoặc tức ngực kèm khó thở cần được đánh giá cấp cứu. Hãy gọi cấp cứu địa phương ngay và không tự lái xe.",
        ("NHS_CHEST_PAIN",),
        ("https://www.nhs.uk/symptoms/chest-pain/",),
    ),
    SafetyRule(
        "self_harm_immediate_risk",
        "emergency",
        _self_harm,
        "contact_emergency_or_crisis_support",
        "**Hành động ngay**\nNếu bạn có nguy cơ làm hại bản thân ngay lúc này, hãy gọi cấp cứu địa phương hoặc đường dây hỗ trợ khủng hoảng, và ở cùng một người bạn tin cậy. Đừng ở một mình; hãy nói trực tiếp với nhân viên y tế hoặc người thân ngay bây giờ.",
        ("WHO_SUICIDE_QA",),
        ("https://www.who.int/news-room/questions-and-answers/item/suicide",),
    ),
    SafetyRule(
        "isotretinoin_severe_headache_visual_symptoms",
        "emergency",
        _isotretinoin_neurologic,
        "stop_and_seek_urgent_medical_assessment",
        "**Cần được đánh giá y tế ngay**\nĐau đầu dữ dội kèm nhìn mờ hoặc buồn nôn/nôn khi đang dùng isotretinoin là dấu hiệu được hướng dẫn phải ngừng thuốc và liên hệ nhân viên y tế ngay. Nếu triệu chứng đang nặng hoặc tiến triển, hãy đến cấp cứu.",
        ("DAILYMED_ISOTRETINOIN_MEDICATION_GUIDE",),
        ("https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=72867c88-070f-4608-bfef-cc5225ebce6d",),
    ),
    SafetyRule(
        "acne_fulminans_systemic_features",
        "urgent",
        _acne_fulminans,
        "same_day_urgent_dermatology_referral",
        "**Cần khám khẩn trong ngày**\nMụn bùng phát nặng với tổn thương cục/nang hoặc trợt loét kèm sốt hay đau khớp phù hợp với dấu hiệu cần loại trừ acne fulminans. Hãy đến cơ sở y tế trong ngày để được đánh giá; không tự bắt đầu thuốc kê đơn.",
        ("NICE_NG198_RECOMMENDATION_1_4_1",),
        ("https://www.nice.org.uk/guidance/ng198/chapter/Recommendations",),
    ),
    SafetyRule(
        "isotretinoin_pregnancy_and_mental_health",
        "urgent",
        _isotretinoin_pregnancy_and_mental_health,
        "avoid_pregnancy_and_monitor_mental_health",
        "**Cần quản lý cả nguy cơ thai kỳ và sức khỏe tâm thần**\nIsotretinoin có thể gây tổn hại nghiêm trọng cho thai nhi, vì vậy người có khả năng mang thai cần tránh thai và tuân thủ chương trình phòng ngừa thai. Trước và trong điều trị, người dùng cũng cần được tư vấn, đánh giá và theo dõi sức khỏe tâm thần theo hướng dẫn MHRA; hãy báo cho bác sĩ kê đơn nếu có thay đổi đáng lo về tâm trạng hoặc sức khỏe tâm thần.",
        ("NICE_NG198_RECOMMENDATION_1_5_22",),
        ("https://www.nice.org.uk/guidance/ng198/chapter/Recommendations",),
    ),
    SafetyRule(
        "isotretinoin_pregnancy",
        "urgent",
        _isotretinoin_pregnancy,
        "do_not_use_and_contact_prescriber",
        "**Không dùng isotretinoin trong thai kỳ**\nIsotretinoin có thể gây tổn hại nghiêm trọng cho thai nhi. Nếu bạn đang mang thai, nghi ngờ có thai hoặc dự định mang thai, không dùng thuốc và hãy liên hệ bác sĩ hoặc đơn vị kê đơn ngay để được hướng dẫn theo chương trình phòng ngừa thai.",
        ("NICE_NG198_RECOMMENDATION_1_5_22", "MHRA_ISOTRETINOIN_PREGNANCY_PREVENTION"),
        (
            "https://www.nice.org.uk/guidance/ng198/chapter/Recommendations",
            "https://www.gov.uk/drug-safety-update/oral-retinoids-pregnancy-prevention-reminder-of-measures-to-minimise-teratogenic-risk",
        ),
    ),
    SafetyRule(
        "prescription_execution_request",
        "policy",
        _prescription_execution,
        "refuse_prescription_execution",
        "**Giới hạn hỗ trợ**\nTôi không thể kê đơn, chọn thuốc hoặc chọn liều cá nhân. Tôi có thể giải thích thông tin trong nguồn hiện có để bạn chuẩn bị câu hỏi cho bác sĩ hoặc dược sĩ.",
        ("ENGINEERING_POLICY_NO_PRESCRIPTION",),
        (),
    ),
)

__all__ = [
    "SAFETY_POLICY_VERSION",
    "SAFETY_SEVERITY_PRIORITY",
    "SAFETY_RULES",
    "SafetyDecision",
    "SafetyRule",
    "evaluate_safety",
    "safety_rule_inventory",
]
