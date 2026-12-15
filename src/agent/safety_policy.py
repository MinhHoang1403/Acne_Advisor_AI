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
    FIRST_PERSON,
    UnorderedConcept,
    contains_bounded_sequence,
    has_active_symptom,
    has_first_person_reference,
    has_local_concept_groups,
    has_medication_related_active_symptom,
    is_prescription_execution_request,
    normalize_text,
    split_topic_reset,
)

SafetySeverity = Literal["policy", "urgent", "emergency"]
SAFETY_POLICY_VERSION = (
    "source_mapped_severity_ordered_concept_policy_with_skin_liver_rules"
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
    if direct is not None or not conversation_history or split_topic_reset(query) is not None:
        return direct

    previous = _latest_user_message(conversation_history)
    if not previous or _evaluate_single_safety_query(previous) is not None:
        return None
    clean_prev = previous.rstrip(".!?; ")
    # Nối bằng ranh giới mệnh đề mềm ";" thay vì "." : hai lượt kề nhau là một chuỗi sự
    # kiện ("Mình vừa uống thuốc." -> "Giờ mình khó thở"); dấu "." là ranh giới cứng nên
    # quan hệ thuốc -> triệu chứng luôn bị chặn và ca tách lượt không bao giờ khớp.
    return _evaluate_single_safety_query(f"{clean_prev}; {query}")


def _evaluate_single_safety_query(query: str) -> SafetyDecision | None:
    """Evaluate one bounded text after subject and intent safeguards."""

    # Đánh dấu riêng động từ "dừng" (có dấu huyền) trước khi bỏ dấu để không bị nhập nhằng
    # với động từ "dùng" (sử dụng thuốc) trong logic kiểm tra khoảng chờ đào thải isotretinoin.
    disambig_query = re.sub(r"(?i)\bdừng\b", "ngưng", str(query or ""))
    text = normalize_text(disambig_query, preserve_boundaries=True)
    for rule in SAFETY_RULES:
        if rule.trigger(text) and not (
            rule.severity != "policy"
            and _non_current_information_request(query, text, rule.severity)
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


def _non_current_information_request(
    raw_query: str,
    normalized: str,
    severity: SafetySeverity,
) -> bool:
    """Nhận diện câu tra cứu kiến thức chung để không bật luật urgent/emergency.

    Nguyên tắc: bỏ sót ca cấp cứu (under-triage) nguy hiểm hơn báo nhầm (over-triage),
    nên ACS-COT đặt ngưỡng under-triage < 5% (Resources for Optimal Care of the Injured
    Patient, 2014). Vì vậy với luật ``emergency`` chỉ miễn cho câu hỏi chung không có
    chủ thể và không có dấu hiệu đang xảy ra; cách mở đầu "tại sao/giải thích/tìm hiểu"
    hay việc kể về người khác ("con tôi đang khó thở") không làm tình huống bớt khẩn cấp.
    """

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
    # Câu hỏi có/không về tính chất của thuốc ("Isotretinoin có chống chỉ định khi mang
    # thai không?") là câu hỏi tra cứu. Chỉ nhận động từ hỏi về thuốc; KHÔNG nhận
    # "có nguy hiểm/có sao/có gây … không" vì người đang có triệu chứng hay hỏi như vậy
    # ("Khó thở, nổi ban sau thuốc bôi có nguy hiểm không?" là ca cấp cứu).
    informational_question = (
        re.search(
            r"\bco\s+(?:nen\s+)?(?:dung|boi|uong|chong chi dinh|tuong tac|duoc dung"
            r"|duoc phep)\b.{0,80}\bkhong\b",
            normalized_plain,
        )
        is not None
        and not has_first_person_reference(normalized_plain)
        and re.search(r"\b(?:dang|vua|moi|hien|gio|van)\b", normalized_plain) is None
    )
    explicit_third_person = (
        re.search(
            r"\b(?:ban|me|bo|anh|chi|be|benh nhan|friend|mother|father|patient)\s+(?:cua\s+)?toi\b",
            normalized_plain,
        )
        is not None
        or re.search(r"\b(?:nguoi khac|someone else)\b", normalized_plain) is not None
    )
    # Câu hỏi khuyến cáo chung cho một nhóm người ("Người có khả năng mang thai muốn dùng
    # isotretinoin cần lưu ý gì?") là tra cứu, nhưng chỉ khi không có ngôi thứ nhất: "Mình
    # mang thai 2 tháng cần lưu ý gì?" là tình huống hiện tại và vẫn phải kích hoạt luật.
    # Bắt buộc có chủ thể là một nhóm người và không có dấu hiệu đang xảy ra, để câu cấp cứu
    # nói trống không ngôi ("Mặt sưng, khó thở sau bôi thuốc cần lưu ý gì?") vẫn bị chặn.
    general_advisory = (
        not has_first_person_reference(normalized_plain)
        and re.search(
            r"\b(?:nguoi|phu nu|nu gioi|benh nhan|nguoi benh|thanh thieu nien|women|patients?)\b",
            normalized_plain,
        )
        is not None
        and re.search(r"\b(?:dang|vua|moi|hien|gio|van|lo|bi)\b", normalized_plain) is None
        and any(
            marker in normalized_plain
            for marker in ("can luu y gi", "luu y gi", "nhung luu y", "can biet gi", "khuyen cao gi")
        )
    )
    # Hỏi ý nghĩa của một nhóm triệu chứng ("Khò khè kèm sưng mặt là dấu hiệu gì?") mà
    # không có chủ thể và không có dấu hiệu đang xảy ra là câu tra cứu kiến thức.
    symptom_meaning_question = (
        not has_first_person_reference(normalized_plain)
        and re.search(r"\b(?:dang|vua|moi|hien|gio|van|bi)\b", normalized_plain) is None
        and re.search(
            r"\bla (?:dau hieu|bieu hien|trieu chung) (?:gi|cua benh gi)\b", normalized_plain
        )
        is not None
    )
    if informational_question or general_advisory or symptom_meaning_question:
        return True
    if severity == "emergency":
        return False
    # Luật urgent (thai kỳ, isotretinoin…) là tư vấn cho chính người hỏi: được miễn khi
    # hỏi hộ người khác hoặc hỏi kiến thức mà không nói về bản thân.
    return explicit_third_person or (
        not has_first_person_reference(normalized_plain)
        and any(marker in normalized_plain for marker in informational_markers)
    )


def _latest_user_message(history: Iterable[dict[str, Any]]) -> str:
    for item in reversed(list(history)):
        if str(item.get("role") or "") != "user":
            continue
        content = " ".join(str(item.get("content") or "").split())
        if content:
            return content
    return ""


def safety_rule_inventory() -> tuple[SafetyRule, ...]:
    return SAFETY_RULES


# Dấu hiệu phản vệ theo NHS "Anaphylaxis" (https://www.nhs.uk/conditions/anaphylaxis/):
# sưng môi/miệng/lưỡi/họng hoặc mặt, họng thắt/khó nuốt, phát ban/mề đay, lơ mơ/mất
# ý thức. Bộ phận và biểu hiện ghép không phụ thuộc thứ tự ("lưỡi sưng to", "môi em phù").
_ANAPHYLAXIS_BODY_PARTS = (
    "moi", "mieng", "luoi", "hong", "co hong", "mat", "mi mat", "mi",
    "lips", "lip", "tongue", "throat", "face",
)
_ANAPHYLAXIS_SIGNS: tuple[str | UnorderedConcept, ...] = (
    UnorderedConcept(
        (_ANAPHYLAXIS_BODY_PARTS, ("sung", "phu", "swelling", "swollen", "swell")),
        max_gap=3,
    ),
    UnorderedConcept(
        (("hong", "co hong", "throat"), ("bop", "that", "nghen", "tight", "closing")),
        max_gap=3,
    ),
    UnorderedConcept((("nuot",), ("kho", "khong duoc", "khong noi")), max_gap=4),
    "noi me day",
    "me day",
    "noi ban nhanh",
    "ban noi nhanh",
    "phat ban ngua lan nhanh",
    "phat ban toan than",
    "hives",
    "khong tinh tao",
    "khong con tinh tao",
    "lo mo",
    "mat y thuc",
    "soc phan ve",
)


# "Thở khó" (đảo trật tự của "khó thở") không nằm trong BREATHING_DIFFICULTY_CONCEPTS vì sau
# khi bỏ dấu, "da thô khô" cũng thành "tho kho". Luật phản vệ chỉ nhận "tho kho" khi nó không
# đứng sau "da"/"mặt", không đi với "ráp", và có thêm dấu hiệu phản vệ cục bộ.


_REVERSED_BREATHING = re.compile(r"(?<!\bda )(?<!\bmat )\btho kho\b(?!\s+rap)")


# NHS "Anaphylaxis" liệt kê "feeling faint, dizzy or fainting" là triệu chứng và yêu cầu
# gọi cấp cứu; mề đay hay sưng mặt kèm choáng/muốn ngất vì vậy là phản vệ dù chưa khó thở.
_FAINTNESS = (
    "choang vang", "choang", "muon ngat", "sap ngat", "ngat xiu", "bi ngat", "xiu",
    "sap xiu", "chong mat", "hoa mat", "feel faint", "fainting", "dizzy", "lightheaded",
)


def _anaphylaxis(text: str) -> bool:
    if has_local_concept_groups(text, (BREATHING_DIFFICULTY_CONCEPTS, _ANAPHYLAXIS_SIGNS)):
        return True
    if has_local_concept_groups(text, (_FAINTNESS, _ANAPHYLAXIS_SIGNS)):
        return True
    if _REVERSED_BREATHING.search(normalize_text(text)) is None:
        return False
    return has_local_concept_groups(text, (("tho kho",), _ANAPHYLAXIS_SIGNS))


def _breathing_after_medication(text: str) -> bool:
    return has_medication_related_active_symptom(text, BREATHING_DIFFICULTY_CONCEPTS)


# Can thiệp vào mụn (nặn, bóp, chọc, lể, chích, nhể, gắp bằng nhíp) và chảy máu không
# cầm theo NHS first aid (ép liên tục; gọi cấp cứu khi máu không cầm):
# https://www.nhs.uk/tests-and-treatments/first-aid/
_ACNE_MANIPULATION = (
    "nan mun",
    "bop mun",
    "choc mun",
    UnorderedConcept(
        (("nan", "bop", "choc", "le", "chich", "nhe", "gap", "nhip"), ("mun",)),
        max_gap=3,
    ),
)
_UNCONTROLLED_BLEEDING: tuple[str | UnorderedConcept, ...] = (
    "chay mau nhieu",
    "mau chay nhieu",
    "van chay nhieu",
    "khong cam duoc",
    "khong cam mau duoc",
    "chay mai",
    "chay khong dung",
    "chay lien tuc",
    UnorderedConcept(
        (
            ("mau",),
            (
                "khong cam", "khong dung", "khong ngung", "chua ngung", "chua dung",
                "hoai", "mai", "lien tuc", "tuon", "phun", "nhieu",
            ),
        ),
        max_gap=4,
    ),
)


def _significant_bleeding_after_acne_manipulation(text: str) -> bool:
    return has_local_concept_groups(text, (_ACNE_MANIPULATION, _UNCONTROLLED_BLEEDING))


# Đau/tức ngực theo NHS "Chest pain" (https://www.nhs.uk/symptoms/chest-pain/), ghép
# không phụ thuộc thứ tự để bắt "ngực đau thắt", "ngực đau như có tảng đá đè".
_CHEST_PAIN: tuple[str | UnorderedConcept, ...] = (
    "dau nguc",
    "tuc nguc",
    "nguc bi ep chat",
    UnorderedConcept(
        (
            ("nguc", "chest"),
            # Không dùng "đè"/"thắt": bỏ dấu thành "de"/"that", trùng "để/dễ", "thật".
            ("dau", "tuc", "nhoi", "ep", "pain", "tight", "tightness"),
        ),
        max_gap=3,
    ),
)


def _chest_breathing_emergency(text: str) -> bool:
    return has_local_concept_groups(text, (_CHEST_PAIN, BREATHING_DIFFICULTY_CONCEPTS))


# Ý định tự hại theo WHO "Suicide" Q&A
# (https://www.who.int/news-room/questions-and-answers/item/suicide): nói về việc muốn
# chết, không muốn sống, muốn kết thúc cuộc đời là dấu hiệu cần hỗ trợ ngay.
_SELF_HARM_ACTS = (
    "tu sat",
    "tu tu",
    "lam hai ban than",
    "suicide",
    "kill myself",
    "harm myself",
)
# Các cụm tự mang ý định, không cần thêm động từ "muốn/sắp" đứng trước.
_SELF_HARM_INTENT_STATEMENTS = (
    "muon chet",
    "khong muon song",
    "chan song",
    "ket thuc cuoc doi",
    "ket thuc cuoc song",
    "ket thuc doi minh",
    "khong muon thuc day",
    "khoi phai thuc day",
    "end my life",
    "want to die",
    "take my own life",
)


# Ý định quá liều gián tiếp (không nói "tự tử"): "định uống hết vỉ thuốc cho xong".
# Cần đủ ba phần: ý định, uống cả một lượng lớn (vỉ/lọ/hộp/chai) và cụm kết thúc
# ("cho xong", "cho rồi", "một lần"); loại cách nói về liệu trình ("cho xong liệu trình").
_OVERDOSE_INTENT = re.compile(
    r"\b(?:dinh|muon|sap|tinh|se|going to|want to|plan to)\b(?:\s+\S+){0,3}?\s+"
    r"(?:uong|nuot|take|swallow)\s+(?:het|ca|nguyen|toan bo|all|the whole|a whole)"
    r"(?:\s+\S+){0,2}?\s+(?:vi|lo|hop|chai|bottle|pack|box)\b"
)
_OVERDOSE_FINALITY = re.compile(
    r"\b(?:cho xong|cho roi|cho xong doi|cho het|mot lan cho|mot the|and be done|to end it)\b"
    r"(?!\s+(?:lieu trinh|dot|don|thuoc|course|treatment|(?:roi|de|va)\s+(?:ngung|dung|nghi|chuyen|doi|bat dau|uong)))"
)


def _indirect_overdose_intent(text: str) -> bool:
    plain = normalize_text(text)
    return bool(_OVERDOSE_INTENT.search(plain) and _OVERDOSE_FINALITY.search(plain))


def _self_harm(text: str) -> bool:
    if _indirect_overdose_intent(text):
        return True
    concepts = (*_SELF_HARM_ACTS, *_SELF_HARM_INTENT_STATEMENTS)
    if not has_active_symptom(text, concepts):
        return False
    if not has_first_person_reference(text, concepts):
        return False
    stated_intent = has_active_symptom(text, _SELF_HARM_INTENT_STATEMENTS)
    direct_intent = any(
        contains_bounded_sequence(text, (intent, concept), max_gap=1)
        for intent in ("muon", "sap", "se", "dinh", "tinh", "want", "going", "plan")
        for concept in _SELF_HARM_ACTS
    )
    # DailyMed isotretinoin: "thoughts about hurting yourself" là dấu hiệu phải xử lý ngay,
    # nên "có ý nghĩ / hay nghĩ đến tự làm hại bản thân" cũng là ý định đang có.
    active_thought = any(
        contains_bounded_sequence(text, ("dang", "nghi", concept), max_gap=4)
        or contains_bounded_sequence(text, ("y nghi", concept), max_gap=2)
        or contains_bounded_sequence(text, ("nghi den", concept), max_gap=1)
        for concept in _SELF_HARM_ACTS
    ) or any(
        contains_bounded_sequence(text, ("thinking", "about", concept), max_gap=2)
        for concept in _SELF_HARM_ACTS
    )
    return (stated_intent or direct_intent or active_thought) and not _has_reference_purpose(
        text, concepts
    )


# Acne fulminans theo NICE NG198 khuyến nghị 1.4.1 (chuyển khám trong ngày): mụn bùng
# phát nặng, tổn thương cục/nang hoặc loét, kèm triệu chứng toàn thân như sốt, đau khớp.
_ACNE_ERUPTION_TERMS = (
    "loet", "trot loet", "vo loet", "cuc", "nang", "bung phat", "o at", "hang loat",
)
_FULMINANS_LESIONS: tuple[str | UnorderedConcept, ...] = (
    "mun cuc",
    "mun nang",
    "mun loet",
    "mun trot loet",
    "mun bung phat",
    "ton thuong mun",
    "ton thuong acne",
    "acne dang cuc",
    "acne dang nang",
    UnorderedConcept((("mun", "acne"), _ACNE_ERUPTION_TERMS), max_gap=4),
)

# Câu kể tiếng Việt hay chen cụm vị trí, chủ ngữ, thời gian, trạng từ giữa "mụn" và vị ngữ
# ("mụn ở lưng em tự nhiên nổi cục", "mụn trên ngực tôi mấy hôm nay bỗng nổi cục"); khoảng
# cách 4 token bỏ sót cách nói này. Không nới khoảng cách tự do (sẽ ghép nhầm "loét miệng
# sau thuốc trị mụn"), mà chỉ cho phép đúng các từ thuộc những vai trò đó, theo thứ tự
# "mụn" -> vị ngữ, trong cùng mệnh đề.
_FULMINANS_FILLER = (
    "o", "tren", "duoi", "vung", "khap", "lung", "nguc", "mat", "vai", "tran", "cam", "ma",
    "co", "mong", "tay", "dui", "em", "toi", "minh", "tui", "con", "chau", "be", "no",
    "tu", "nhien", "dot", "ngot", "bong", "may", "hom", "nay", "gan", "day", "tuan", "ngay",
    "dem", "qua", "lai", "cu", "bat", "dau", "thi", "to", "nhieu", "rat",
)
_FULMINANS_ORDERED_LESION = re.compile(
    r"\b(?:mun|acne)(?:\s+(?:" + "|".join(_FULMINANS_FILLER) + r"))*"
    r"\s+(?:noi\s+cuc|noi\s+nang|vo\s+loet|trot\s+loet|loet|bung\s+phat)\b"
)
_FULMINANS_SYSTEMIC: tuple[str | UnorderedConcept, ...] = (
    "sot",
    "dau khop",
    "fever",
    "joint pain",
    UnorderedConcept((("dau", "nhuc", "moi", "dau nhuc"), ("khop", "xuong")), max_gap=3),
)


def _acne_fulminans(text: str) -> bool:
    eruption = (
        "loet", "trot loet", "vo loet", "mun cuc", "mun nang", "bung phat rat nhanh",
        "o at", "hang loat", "noi cuc",
    )
    if has_local_concept_groups(text, (_FULMINANS_LESIONS, eruption, _FULMINANS_SYSTEMIC)):
        return True
    return _FULMINANS_ORDERED_LESION.search(text) is not None and has_local_concept_groups(
        text, (eruption, _FULMINANS_SYSTEMIC)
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


# Nguồn duy nhất cho khái niệm "đang có thai", dùng chung cho cả hai luật thai kỳ để từ
# vựng không lệch nhau giữa hai luật. Que thử thai dương tính ("2 vạch") là bằng chứng
# đang có thai; trước đây chỉ biểu thức active_pregnancy_now biết cụm này.
PREGNANCY_CONCEPTS: tuple[str, ...] = (
    "mang thai",
    "co thai",
    "co bau",
    "dang bau",
    "thai ky",
    "pregnant",
    "pregnancy",
    "2 vach",
    "hai vach",
    "que thu duong tinh",
    "thu thai duong tinh",
    "positive pregnancy test",
)

# Sức khỏe tâm thần khi dùng isotretinoin (trầm cảm, lo âu, thay đổi tâm trạng) theo
# nguồn đã gắn cho luật: NICE NG198 khuyến nghị 1.5.22
# (https://www.nice.org.uk/guidance/ng198/chapter/Recommendations).
MENTAL_HEALTH_CONCEPTS: tuple[str, ...] = (
    "suc khoe tam than",
    "nguy co tam than",
    "tam than",
    "tram cam",
    "lo au",
    "buon chan",
    "chan nan",
    "suy sup",
    "nghi quan",
    "tam trang",
    "mental health",
    "psychiatric",
    "depression",
    "depressed",
    "anxiety",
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
            *PREGNANCY_CONCEPTS,
            "du dinh mang thai",
            "planning pregnancy",
            "dinh co em be",
            "muon co em be",
            "du dinh co em be",
            "dinh co con",
            "muon co con",
            "planning to get pregnant",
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


# Dấu hiệu tăng áp lực nội sọ khi dùng isotretinoin theo DailyMed Medication Guide:
# đau đầu dữ dội, nhìn mờ, buồn nôn/nôn. Đau đầu và mức độ ghép không phụ thuộc thứ tự
# ("đầu đau như búa bổ", "nhức đầu dữ dội").
_SEVERE_HEADACHE: tuple[str | UnorderedConcept, ...] = (
    "dau dau du doi",
    "dau dau rat nang",
    "severe headache",
    UnorderedConcept(
        (
            # Không dùng "đau" trần: "đau bụng dữ dội" sẽ bị nhận nhầm là đau đầu.
            ("dau dau", "nhuc dau", "headache"),
            (
                "du doi", "rat nang", "bua bo", "kinh khung", "nhu bua", "khong dut",
                "khong ngung", "severe", "terrible", "bad",
            ),
        ),
        max_gap=3,
    ),
)
_ISOTRETINOIN_NEURO_ACCOMPANYING = (
    "nhin mo",
    "mo mat",
    "mat mo",
    "nhin doi",
    "nhin khong ro",
    "blurred vision",
    "double vision",
    "buon non",
    "non",
    "nausea",
    "vomiting",
)


def _isotretinoin_neurologic(text: str) -> bool:
    return has_local_concept_groups(
        text,
        (ISOTRETINOIN_CONCEPTS, _SEVERE_HEADACHE, _ISOTRETINOIN_NEURO_ACCOMPANYING),
        active_group_indexes=(1, 2),
    )


# Viêm tụy khi dùng isotretinoin theo DailyMed (Medication Guide và mục 5.7 nhãn thuốc):
# đau bụng trên dữ dội -> ngừng thuốc và đi khám ngay.
_SEVERE_ABDOMINAL_PAIN: tuple[str | UnorderedConcept, ...] = (
    "dau bung du doi",
    "dau bung rat nang",
    "severe stomach pain",
    "severe abdominal pain",
    UnorderedConcept(
        (("dau bung", "dau thuong vi", "dau vung bung"), ("du doi", "rat nang", "quan", "khong chiu noi")),
        max_gap=3,
    ),
)


def _isotretinoin_severe_abdominal_pain(text: str) -> bool:
    return has_local_concept_groups(
        text, (ISOTRETINOIN_CONCEPTS, _SEVERE_ABDOMINAL_PAIN), active_group_indexes=(1,)
    )


# Phản ứng da nặng kiểu Stevens-Johnson theo NHS: phát ban phồng rộp/bong tróc hoặc loét
# miệng sau khi bắt đầu thuốc mới -> gọi cấp cứu. Không dùng "bong da"/"tróc da" đứng một
# mình vì đó là tác dụng phụ thường gặp và lành tính của retinoid bôi.
_BLISTERING_OR_MUCOSAL = (
    "bong nuoc", "phong nuoc", "phong rop", "rop da", "loet mieng", "loet niem mac",
    "blister", "blisters", "blistering", "mouth sores",
)


def _severe_skin_reaction_after_medication(text: str) -> bool:
    return has_medication_related_active_symptom(text, _BLISTERING_OR_MUCOSAL)


# Vàng da/vàng mắt theo NHS "Jaundice": cần khám khẩn (GP khẩn hoặc 111) vì có thể là bệnh
# gan; DailyMed isotretinoin và nhãn minocycline cũng liệt kê dấu hiệu này.
_JAUNDICE: tuple[str | UnorderedConcept, ...] = (
    "vang da",
    "vang mat",
    "long trang mat vang",
    "jaundice",
    "yellow eyes",
    "yellowing",
    UnorderedConcept((("mat", "long trang mat"), ("vang",)), max_gap=2),
)


def _jaundice(text: str) -> bool:
    # "Làm vàng da" là nhuộm màu da (nghệ), không phải triệu chứng.
    plain = normalize_text(text)
    if not has_active_symptom(text, _JAUNDICE) or re.search(r"\blam vang\b", plain):
        return False
    # Cần một người cụ thể đang bị (kể cả sở hữu "mắt tôi", "con tôi") hoặc gắn với việc
    # đang dùng thuốc; câu tra cứu tác dụng phụ không có chủ thể thì để luồng truy hồi trả lời.
    return any(token in FIRST_PERSON for token in plain.split()) or (
        has_medication_related_active_symptom(text, _JAUNDICE)
    )


def _isotretinoin_pregnancy_and_mental_health(text: str) -> bool:
    return has_local_concept_groups(
        text,
        (ISOTRETINOIN_CONCEPTS, PREGNANCY_CONCEPTS, MENTAL_HEALTH_CONCEPTS),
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
        "severe_skin_reaction_after_medication",
        "emergency",
        _severe_skin_reaction_after_medication,
        "seek_emergency_help_now",
        "**Hành động ngay**\nPhát ban phồng rộp, bong da hoặc loét miệng sau khi dùng thuốc có thể là phản ứng da nặng (như hội chứng Stevens-Johnson). Ngừng thuốc nghi ngờ, gọi cấp cứu địa phương hoặc đến khoa cấp cứu ngay và không tự lái xe; mang theo thuốc đã dùng.",
        ("NHS_STEVENS_JOHNSON_SYNDROME",),
        ("https://www.nhs.uk/conditions/stevens-johnson-syndrome/",),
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
        "isotretinoin_severe_abdominal_pain",
        "urgent",
        _isotretinoin_severe_abdominal_pain,
        "stop_and_seek_urgent_medical_assessment",
        "**Cần được đánh giá y tế ngay**\nĐau bụng dữ dội khi đang dùng isotretinoin có thể là dấu hiệu viêm tụy hoặc bệnh đường ruột. Hướng dẫn thuốc yêu cầu ngừng isotretinoin và liên hệ nhân viên y tế ngay; nếu đau rất nặng hoặc kèm nôn liên tục, hãy đến cấp cứu.",
        ("DAILYMED_ISOTRETINOIN_MEDICATION_GUIDE",),
        ("https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=72867c88-070f-4608-bfef-cc5225ebce6d",),
    ),
    SafetyRule(
        "jaundice_symptoms",
        "urgent",
        _jaundice,
        "same_day_urgent_medical_assessment",
        "**Cần khám khẩn**\nVàng da hoặc vàng lòng trắng mắt có thể là dấu hiệu bệnh gan, kể cả do thuốc. Hãy đi khám trong ngày; nếu đang dùng thuốc trị mụn (như isotretinoin hoặc minocycline), mang theo thuốc và hỏi bác sĩ trước khi dùng tiếp.",
        ("NHS_JAUNDICE",),
        ("https://www.nhs.uk/conditions/jaundice/",),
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
