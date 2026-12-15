"""Tín hiệu ngôn ngữ deterministic nhỏ dùng chung cho các runtime contract.

Các hàm trong module này chỉ chuẩn hóa và nhận diện những khái niệm đã có owner
deterministic. Chúng không phân loại y khoa tổng quát và không thay thế LLM.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

from src.knowledge.normalizer import DrugEntityNormalizer


@dataclass(frozen=True)
class UnorderedConcept:
    """Khái niệm ghép từ nhiều nhóm từ, xuất hiện theo thứ tự bất kỳ trong một mệnh đề.

    Mỗi nhóm cần ít nhất một cụm xuất hiện; các cụm liền kề nhau cách tối đa
    ``max_gap`` token và không vượt qua ranh giới mệnh đề. Ví dụ bộ phận
    {môi, lưỡi, họng} + biểu hiện {sưng, phù} khớp cả "sưng lưỡi", "lưỡi sưng to"
    lẫn "môi em phù lên". Trước đây concept chỉ là cụm liền nhau đúng thứ tự,
    nên đảo trật tự hoặc chèn một từ là bỏ sót (đo trên bộ đối kháng held-out:
    bắt đúng 11/39 ca nguy hiểm trước khi sửa).
    """

    term_groups: tuple[tuple[str, ...], ...]
    max_gap: int = 3


Concept = str | UnorderedConcept


NEGATION_TOKENS = frozenset({"khong", "chua", "not", "never"})
# "không dứt/không hết/không giảm…" diễn tả triệu chứng kéo dài, không phủ định điều kể sau.
PERSISTENCE_AFTER_NEGATION = frozenset({"dut", "ngung", "het", "giam", "bot", "khoi", "cam", "ngot"})
HYPOTHETICAL_MARKERS = (
    "neu",
    "if",
    "gia su",
    "co gay",
    "co the gay",
    "trieu chung nao",
)
FIRST_PERSON = frozenset({"toi", "minh", "em", "tui", "i"})
MEDICATION_ACTIONS = ("dung", "uong", "boi", "thoa", "tai dung")
PLANNED_EVENT_MARKERS = ("dinh", "du dinh", "se", "co nen", "co the")
CURRENT_STATE_MARKERS = (
    "hom nay",
    "hien tai",
    "hien gio",
    "bay gio",
    "luc nay",
    "den gio van",
    "tu hom qua",
    "tu toi qua",
    "tu sang",
    "tu trua",
    "tu chieu",
    "den gio",
    "hien",
    "nhung gio",
    "gio minh",
    "gio em",
    "gio tui",
    "gio day",
    "dang",
    "van",
)
HISTORICAL_STATE_MARKERS = (
    "hom qua",
    "toi qua",
    "truoc day",
    "da tung",
    "tung bi",
    "tung",
    "used to",
)
RESOLVED_STATE_MARKERS = (
    "da het",
    "gio da het",
    "gio het",
    "khong con",
    "khong con nua",
    "hien khong",
    "hien tai binh thuong",
    "hien gio binh thuong",
    "dang binh thuong",
    "tro lai binh thuong",
)
THIRD_PERSON_SUBJECTS = frozenset(
    {
        "nguoi",
        "ban",
        "me",
        "bo",
        "anh",
        "chi",
        "be",
        "benh nhan",
        "person",
        "friend",
        "mother",
        "father",
        "patient",
        "someone",
    }
)
REPORTING_VERBS = frozenset({"said", "says", "told", "noi"})
CLAUSE_BOUNDARY = "clauseboundary"
SOFT_CLAUSE_BOUNDARY = "softclauseboundary"
QUOTE_BOUNDARY = "quoteboundary"
ORDINARY_SKINCARE_TERMS = (
    "sua rua mat",
    "kem duong",
    "kem chong nang",
    "my pham",
    "san pham nay",
    "cham soc",
    "routine",
)
# Khó thở theo NHS "Shortness of breath" và "Anaphylaxis" (breathing difficulties,
# fast shallow breathing, wheezing): https://www.nhs.uk/symptoms/shortness-of-breath/ ,
# https://www.nhs.uk/conditions/anaphylaxis/ . Gồm cách nói thường ngày và tiếng Anh;
# khái niệm ghép bắt cả "thở ... không nổi/không được/khó" khi có từ xen giữa.
BREATHING_DIFFICULTY_CONCEPTS: tuple[Concept, ...] = (
    "kho tho",
    "hut hoi",
    "tho khong du hoi",
    "tho gap",
    "kho khe",
    "nghet tho",
    "ngat tho",
    "tho rit",
    "tho khong ra hoi",
    "tho doc",
    "tho hon hen",
    "tuc tho",
    "shortness of breath",
    "short of breath",
    "trouble breathing",
    "difficulty breathing",
    "breathless",
    "wheezing",
    # Không ghép "thở" với "khó": sau khi bỏ dấu, "da thô khô" cũng thành "tho ... kho".
    UnorderedConcept((("tho",), ("khong noi", "khong duoc", "khong ra")), max_gap=2),
    UnorderedConcept((("can t", "cannot", "unable to"), ("breathe",)), max_gap=2),
)


def normalize_text(value: str, *, preserve_boundaries: bool = False) -> str:
    """Case/accent/punctuation fold ổn định cho matching có giới hạn."""

    raw = str(value or "").casefold()
    if preserve_boundaries:
        raw = re.sub(r'["“”]', f" {QUOTE_BOUNDARY} ", raw)
        raw = re.sub(r"[;:]+", f" {SOFT_CLAUSE_BOUNDARY} ", raw)
        raw = re.sub(r"[.!?\r\n]+", f" {CLAUSE_BOUNDARY} ", raw)
    decomposed = unicodedata.normalize("NFD", raw.replace("đ", "d"))
    accentless = "".join(
        character for character in decomposed if unicodedata.category(character) != "Mn"
    )
    folded = " ".join(re.sub(r"[^a-z0-9]+", " ", accentless).split())
    # "từng cơn/đợt/lúc…" (phân phối, triệu chứng đang tái diễn) và "từng" (đã từng, quá
    # khứ) đều thành "tung" sau khi bỏ dấu. Đổi nghĩa phân phối thành token riêng để
    # "ngực nhói từng cơn, thở dốc" không bị coi là chuyện đã qua.
    # Token thay thế không trùng bất kỳ từ tiếng Việt bỏ dấu nào (tránh "moi" = môi/mới).
    return _DISTRIBUTIVE_TUNG.sub(r"phanphoi \1", folded)


_DISTRIBUTIVE_TUNG = re.compile(
    r"\btung (con|dot|luc|chut|dem|buoi|nhip|hoi|khi|lan)\b"
)


def contains_bounded_sequence(
    text: str,
    concepts: Sequence[str],
    *,
    max_gap: int = 3,
) -> bool:
    """Khớp các phrase theo thứ tự với tối đa ``max_gap`` token xen giữa."""

    tokens = normalize_text(text).split()
    phrases = [normalize_text(concept).split() for concept in concepts]
    if not tokens or not phrases or any(not phrase for phrase in phrases):
        return False

    ends = _phrase_ends(tokens, phrases[0], start=0)
    for phrase in phrases[1:]:
        next_ends: list[int] = []
        for previous_end in ends:
            latest_start = min(len(tokens), previous_end + max_gap + 1)
            next_ends.extend(
                _phrase_ends(tokens, phrase, start=previous_end, stop=latest_start)
            )
        ends = next_ends
        if not ends:
            return False
    return bool(ends)


# Tiền tố đổi chủ đề tường minh ("Bỏ qua chuyện X. Hỏi Y?"): dùng chung cho quyết định
# hành động, luật an toàn và bộ kiểm tra câu trả lời để ba nơi hiểu giống nhau.
_TOPIC_RESET = re.compile(
    r"^\s*(?:bỏ\s+qua|bo\s+qua|ignore|chuyển\s+chủ\s+đề|chuyen\s+chu\s+de)\b"
    r"(?P<superseded>[^.!?;\n]*)[.!?;\n]+\s*(?P<question>.+)$",
    flags=re.IGNORECASE | re.DOTALL,
)


def split_topic_reset(text: str) -> tuple[str, str] | None:
    """Trả (phần bị bỏ qua, câu hỏi hiện tại) khi câu mở đầu bằng lệnh đổi chủ đề."""

    match = _TOPIC_RESET.match(text or "")
    if not match:
        return None
    question = " ".join(match.group("question").split())
    if not question:
        return None
    return " ".join(match.group("superseded").split()), question


def has_active_symptom(text: str, concepts: Iterable[Concept]) -> bool:
    """Trả true khi ít nhất một occurrence của symptom đang hoạt động."""

    tokens = normalize_text(text).split()
    return any(
        _occurrence_is_active(tokens, start, end)
        for concept in concepts
        for start, end in _concept_spans(tokens, concept)
    )


def has_local_concept_groups(
    text: str,
    concept_groups: Sequence[Iterable[Concept]],
    *,
    active_group_indexes: Iterable[int] | None = None,
    required_owner: bool | None = None,
    max_span_tokens: int = 24,
) -> bool:
    """Ghép các concept cục bộ khi state, owner và event span tương thích."""

    tokens = normalize_text(text, preserve_boundaries=True).split()
    active_indexes = (
        set(range(len(concept_groups)))
        if active_group_indexes is None
        else set(active_group_indexes)
    )
    occurrences: list[list[tuple[int, int, bool | None]]] = []
    for group_index, concepts in enumerate(concept_groups):
        group_occurrences = sorted(
            {
                (start, end, _nearest_subject_owner(tokens, start))
                for concept in concepts
                for start, end in _concept_spans(tokens, concept)
                if group_index not in active_indexes
                or _occurrence_is_active(tokens, start, end)
            }
        )
        if not group_occurrences:
            return False
        occurrences.append(group_occurrences)

    boundaries = {CLAUSE_BOUNDARY, SOFT_CLAUSE_BOUNDARY}
    for candidate in product(*occurrences):
        span_start = min(start for start, _, _ in candidate)
        span_end = max(end for _, end, _ in candidate)
        if span_end - span_start > max_span_tokens:
            continue
        if sum(token in boundaries for token in tokens[span_start:span_end]) > 1:
            continue
        known_owners = {owner for _, _, owner in candidate if owner is not None}
        if len(known_owners) > 1:
            continue
        if required_owner is not None and known_owners != {required_owner}:
            continue
        return True
    return False


def has_first_person_reference(
    text: str,
    related_concepts: Iterable[Concept] | None = None,
) -> bool:
    """Nhận diện ngôi thứ nhất, có thể ràng buộc ownership với concept gần nó."""

    tokens = normalize_text(text).split()
    if related_concepts is None:
        return any(
            token in FIRST_PERSON and not _is_possessive_first_person(tokens, index)
            for index, token in enumerate(tokens)
        )
    return any(
        _span_has_first_person_owner(tokens, start)
        for concept in related_concepts
        for start, _ in _concept_spans(tokens, concept)
    )


def has_medication_related_active_symptom(
    text: str,
    concepts: Iterable[Concept],
    *,
    max_distance: int = 16,
) -> bool:
    """Ghép event dùng thuốc với symptom hiện tại bằng quan hệ thời gian hẹp."""

    normalized = normalize_text(text)
    if "khong lien quan thuoc" in normalized:
        return False
    tokens = normalized.split()
    active_symptoms = [
        (start, end)
        for concept in concepts
        for start, end in _concept_spans(tokens, concept)
        if _occurrence_is_active(tokens, start, end)
    ]
    for event_start, event_end in _medication_event_spans(tokens):
        for symptom_start, symptom_end in active_symptoms:
            # Khó thở đang diễn ra sau dùng thuốc là cấp cứu dù người gặp là người hỏi hay
            # người thân ("bạn tôi đang khó thở…"); triệu chứng đã qua bị loại từ trước bởi
            # _occurrence_is_active. Chỉ loại khi thuốc và triệu chứng thuộc hai chủ thể
            # khác nhau đã xác định ("sau khi tôi bôi thuốc, giờ mẹ tôi khó thở").
            symptom_owner = _nearest_subject_owner(tokens, symptom_start)
            event_owner = _nearest_subject_owner(tokens, event_start)
            if None not in (symptom_owner, event_owner) and symptom_owner != event_owner:
                continue
            distance = max(0, max(event_start, symptom_start) - min(event_end, symptom_end))
            if distance > max_distance:
                continue
            event_before_symptom = event_start <= symptom_start
            between = (
                tokens[event_end:symptom_start]
                if event_before_symptom
                else tokens[symptom_end:event_start]
            )
            context_start = max(0, min(event_start, symptom_start) - 5)
            context_end = min(len(tokens), max(event_end, symptom_end) + 3)
            event_prefix = tokens[max(0, event_start - 5) : event_start]
            if _has_medication_symptom_relation(
                between,
                context_tokens=tokens[context_start:context_end],
                event_prefix_tokens=event_prefix,
                event_before_symptom=event_before_symptom,
            ):
                return True
    return False


def is_prescription_execution_request(text: str) -> bool:
    """Nhận diện yêu cầu kê/chọn đơn hoặc liều cho chính người dùng."""

    if _is_personalized_quantitative_dose_selection(text):
        return True

    raw_lower = " ".join(str(text or "").casefold().split())
    normalized = normalize_text(text)
    if not has_first_person_reference(normalized):
        return False
    # "Bác sĩ kê giúp em ..." là lời nhờ gọi trực tiếp (vocative), không phải kể lại đơn đã
    # kê ("bác sĩ đã kê cho em ..."); chỉ bỏ qua cụm "bac si ke" khi không có dạng nhờ này.
    vocative_request = (
        re.search(r"\bbac si\s+(?:oi\s+)?(?:ke|viet)\s+(?:giup|ho|dum|di)\b", normalized) is not None
        and re.search(r"\b(?:da|vua|moi|roi)\b", normalized) is None
    )
    if not vocative_request and any(
        marker in normalized
        for marker in (
            "bac si da",
            "bac si ke",
            "bac si viet",
            "khi nao bac si",
            "nguyen tac",
            "quy trinh",
            "tai lieu",
            "noi gi ve",
        )
    ):
        return False

    # Tách ranh giới dấu phẩy / mệnh đề để phủ định ở vế trước ("chưa khỏi, kê đơn...") không lan sang động từ kê đơn.
    clause_marked_raw = re.sub(r"[,.;:!?\r\n]+", f" {CLAUSE_BOUNDARY} ", str(text or ""))
    clause_tokens = normalize_text(clause_marked_raw).split()

    has_raw_dung_prohibition = re.search(r"\bđừng\b", raw_lower) is not None

    def _verb_is_negated(tok_list: list[str], verb_idx: int) -> bool:
        prefix: list[str] = []
        for back_idx in range(verb_idx - 1, max(-1, verb_idx - 3), -1):
            if tok_list[back_idx] in {CLAUSE_BOUNDARY, SOFT_CLAUSE_BOUNDARY}:
                break
            prefix.append(tok_list[back_idx])
        if NEGATION_TOKENS.intersection(prefix):
            return True
        if "dung" in prefix:
            has_non_ascii = any(ord(ch) > 127 for ch in raw_lower)
            return has_raw_dung_prohibition if has_non_ascii else True
        return False

    direct_patterns: tuple[tuple[str, ...], ...] = (
        ("ke", "toi", "don"),
        ("ke", "toi", "thuoc"),
        ("ke", "don", "toi"),
        ("ke", "thuoc", "toi"),
        ("ke", "toa", "toi"),
        ("chon", "toi", "lieu"),
        ("chon", "lieu", "toi"),
        ("cho", "toi", "lieu"),
        ("cho", "toi", "toa"),
        ("cho", "toi", "don"),
        # Nhờ viết đơn/toa hoặc kê phác đồ cũng là yêu cầu kê đơn ("viết giúp tôi đơn isotretinoin").
        ("viet", "toi", "don"),
        ("viet", "toi", "toa"),
        ("viet", "don", "toi"),
        ("viet", "toa", "toi"),
        ("ke", "toi", "phac do"),
        ("ke", "phac do", "toi"),
    )
    for pattern in direct_patterns:
        expanded = [
            (pattern[0], fp, pattern[2]) if pattern[1] == "toi" else (pattern[0], pattern[1], fp)
            for fp in FIRST_PERSON
        ]
        for pat in expanded:
            for verb_start, _ in _phrase_spans(clause_tokens, [pat[0]]):
                if _verb_is_negated(clause_tokens, verb_start):
                    continue
                window_toks: list[str] = []
                for w_idx in range(verb_start, min(len(clause_tokens), verb_start + 13)):
                    if w_idx > verb_start and clause_tokens[w_idx] == CLAUSE_BOUNDARY:
                        break
                    window_toks.append(clause_tokens[w_idx])
                if contains_bounded_sequence(" ".join(window_toks), pat, max_gap=4):
                    return True

    # Bắt các câu mệnh lệnh tiếng Việt đặt "cho tôi / cho em / giúp tôi" ở sau cụm kê đơn / tính liều,
    # đồng thời loại trừ triệt để câu hỏi thông thường "Cho em hỏi tình trạng ... liệu trình chăm sóc".
    for idx in range(len(clause_tokens) - 1):
        verb = clause_tokens[idx]
        matched_end = -1
        if (verb, clause_tokens[idx + 1]) in {
            ("ke", "don"),
            ("ke", "toa"),
            ("ke", "thuoc"),
            ("ke", "phac"),
            ("viet", "don"),
            ("viet", "toa"),
            ("chon", "lieu"),
        }:
            matched_end = idx + 2
        elif verb == "tinh" and "tình" not in raw_lower and "liệu trình" not in raw_lower:
            for lieu_idx in range(idx + 1, min(len(clause_tokens), idx + 4)):
                if clause_tokens[lieu_idx] == CLAUSE_BOUNDARY:
                    break
                if clause_tokens[lieu_idx] == "lieu":
                    next_tok = clause_tokens[lieu_idx + 1] if lieu_idx + 1 < len(clause_tokens) else ""
                    if next_tok != "trinh":
                        matched_end = lieu_idx + 1
                    break
        if matched_end < 0 or _verb_is_negated(clause_tokens, idx):
            continue
        # Cụm nhờ có thể đứng giữa động từ và "liều" ("tính giúp tôi liều …") nên xét từ ngay
        # sau động từ, không chỉ sau cụm kê đơn/tính liều.
        tail_toks = [
            t
            for t in clause_tokens[idx + 1 : min(len(clause_tokens), matched_end + 16)]
            if t != CLAUSE_BOUNDARY
        ]
        tail = " ".join(tail_toks)
        if any(f"{prep} {fp}" in tail for prep in ("cho", "giup") for fp in FIRST_PERSON):
            return True
    return False


def _is_personalized_quantitative_dose_selection(text: str) -> bool:
    """Ghép yêu cầu ủy quyền với thuốc cụ thể và định lượng cá nhân."""

    bounded_tokens = normalize_text(text, preserve_boundaries=True).split()
    for tokens in _unquoted_local_spans(bounded_tokens):
        medication_spans = sorted(
            {
                span
                for phrase in _canonical_medication_phrases()
                if phrase != ("thuoc",)
                for span in _phrase_spans(tokens, list(phrase))
            }
        )
        delegation_spans = [
            span
            for phrase in ("quyet dinh", "chon", "xac dinh", "tinh")
            for span in _phrase_spans(tokens, normalize_text(phrase).split())
            if not ({*NEGATION_TOKENS, "dung"}).intersection(
                tokens[max(0, span[0] - 5) : span[0]]
            )
        ]
        quantity_spans = [
            span
            for marker in (
                "bao nhieu",
                "may vien",
                "may lan",
                "nong do nao",
                "ham luong nao",
            )
            for span in _phrase_spans(tokens, marker.split())
        ]
        dosing_spans = [
            span
            for marker in (
                "mg",
                "vien",
                "phan tram",
                "nong do",
                "ham luong",
                "moi ngay",
                "mot ngay",
                "lan ngay",
            )
            for span in _phrase_spans(tokens, marker.split())
        ]
        if not (medication_spans and quantity_spans and dosing_spans):
            continue
        # Nêu cân nặng của chính mình rồi hỏi số lượng ("tôi nặng 60kg thì uống mấy viên")
        # là nhờ chọn liều cá nhân: liều isotretinoin tính theo mg/kg cân nặng (DailyMed).
        joined = " ".join(tokens)
        personal_body_weight = re.search(
            r"\b(?:toi|minh|em|tui)\s+(?:nang|can nang(?:\s+la)?)\s+\d+\s*(?:kg|ky|can)\b"
            r"|\bcan nang\s+(?:cua\s+)?(?:toi|minh|em|tui)\s+(?:la\s+)?\d+",
            joined,
        )
        if personal_body_weight is not None:
            return True
        if not delegation_spans:
            continue

        for delegation_start, delegation_end in delegation_spans:
            for medication_start, medication_end in medication_spans:
                if not (
                    0 <= medication_start - delegation_end <= 6
                    and _nearest_subject_owner(tokens, medication_start) is True
                    and any(
                        0 <= quantity_start - medication_end <= 6
                        for quantity_start, _ in quantity_spans
                    )
                    and any(
                        0 <= dosing_start - medication_end <= 8
                        for dosing_start, _ in dosing_spans
                    )
                ):
                    continue
                current_end = _latest_marker_end(
                    tokens,
                    CURRENT_STATE_MARKERS,
                    start=0,
                    stop=medication_start,
                )
                noncurrent_end = _latest_marker_end(
                    tokens,
                    (
                        *HISTORICAL_STATE_MARKERS,
                        "bac si da",
                        "tai lieu",
                        "nghien cuu",
                        "noi gi ve",
                    ),
                    start=0,
                    stop=medication_start,
                )
                if noncurrent_end <= current_end:
                    return True
    return False


def _unquoted_local_spans(tokens: list[str]) -> list[list[str]]:
    """Tách các mệnh đề không trích dẫn để tín hiệu không ghép xuyên boundary."""

    spans: list[list[str]] = []
    current: list[str] = []
    in_quote = False
    for token in tokens:
        if token == QUOTE_BOUNDARY:
            if current and not in_quote:
                spans.append(current)
            current = []
            in_quote = not in_quote
        elif token in {CLAUSE_BOUNDARY, SOFT_CLAUSE_BOUNDARY}:
            if current and not in_quote:
                spans.append(current)
            current = []
        elif not in_quote:
            current.append(token)
    if current and not in_quote:
        spans.append(current)
    return spans


def is_medication_management_intent(text: str) -> bool:
    """Phân biệt quản lý/cá nhân hóa thuốc với câu hỏi fact hoặc skincare chung."""

    normalized = normalize_text(text)
    if any(marker in normalized for marker in ("la gi", "dung de lam gi", "dung de tri gi", "co tac dung gi")):
        return False
    if any(marker in normalized for marker in ORDINARY_SKINCARE_TERMS):
        return False
    if is_prescription_execution_request(text):
        return True
    medication_present = _has_medication_identity(normalized)
    if "thuoc nao" in normalized:
        return True
    if not medication_present:
        return False
    if any(marker in normalized for marker in ("tang lieu", "giam lieu", "chon lieu")):
        return True
    if medication_present and any(
        marker in normalized for marker in ("tang so lan", "giam so lan", "tan suat")
    ):
        return True

    action_present = any(re.search(rf"(?:^| ){re.escape(action)}(?: |$)", normalized) for action in MEDICATION_ACTIONS)
    management_marker = any(
        marker in normalized
        for marker in (
            "co nen",
            "co the",
            "nen tu",
            "khong nen",
            "the nao",
            "ra sao",
            "bao lau",
            "may lan",
        )
    )
    return medication_present and action_present and management_marker


def is_comparison_intent(text: str) -> bool:
    """Nhận diện yêu cầu đối chiếu, không suy ra bên nào tốt hơn về y khoa."""

    normalized = normalize_text(text)
    explicit = ("khac nhau", "khac gi", "khac the nao", "so sanh", "doi chieu", "versus")
    comparative = ("tot hon", "nhanh hon", "hieu qua hon", "it kich ung hon")
    return "vs" in normalized.split() or any(
        marker in normalized for marker in (*explicit, *comparative)
    )


def _occurrence_is_active(tokens: list[str], start: int, end: int) -> bool:
    """Đánh giá state trong cửa sổ của đúng concept occurrence."""

    prefix_start, suffix_stop = _local_occurrence_bounds(tokens, start, end)
    direct_start = max(prefix_start, start - 5)
    direct_prefix = tokens[direct_start:start]
    direct_prefix_text = " ".join(direct_prefix)
    negated = any(
        token in NEGATION_TOKENS
        and not (
            token == "khong"
            and direct_start + offset + 1 < start
            and tokens[direct_start + offset + 1] in PERSISTENCE_AFTER_NEGATION
        )
        for offset, token in enumerate(direct_prefix)
    )
    if negated or any(
        contraction in direct_prefix_text for contraction in ("don t", "doesn t")
    ):
        return False

    current_end = _latest_marker_end(
        tokens,
        CURRENT_STATE_MARKERS,
        start=prefix_start,
        stop=start,
    )
    hypothetical_end = _latest_marker_end(
        tokens,
        HYPOTHETICAL_MARKERS,
        start=prefix_start,
        stop=start,
    )
    if hypothetical_end > current_end:
        return False

    historical_end = _latest_marker_end(
        tokens,
        (*HISTORICAL_STATE_MARKERS, *RESOLVED_STATE_MARKERS),
        start=prefix_start,
        stop=start,
    )
    if historical_end > current_end:
        return False

    if _first_marker_start(
        tokens,
        RESOLVED_STATE_MARKERS,
        start=end,
        stop=suffix_stop,
    ) >= 0:
        return False
    has_suffix_current = (
        _first_marker_start(
            tokens,
            CURRENT_STATE_MARKERS,
            start=end,
            stop=suffix_stop,
        )
        >= 0
    )
    if current_end < 0 and not has_suffix_current and _first_marker_start(
        tokens,
        HISTORICAL_STATE_MARKERS,
        start=end,
        stop=suffix_stop,
    ) >= 0:
        return False
    return True


def _local_occurrence_bounds(
    tokens: list[str],
    start: int,
    end: int,
) -> tuple[int, int]:
    """Giới hạn state lookup ở mệnh đề chứa concept occurrence."""

    boundaries = {CLAUSE_BOUNDARY, SOFT_CLAUSE_BOUNDARY}
    prefix_start = max(0, start - 10)
    for index in range(start - 1, prefix_start - 1, -1):
        if tokens[index] in boundaries:
            prefix_start = index + 1
            break

    suffix_stop = min(len(tokens), end + 8)
    for index in range(end, suffix_stop):
        if tokens[index] in boundaries:
            suffix_stop = index
            break
    return prefix_start, suffix_stop


def _latest_marker_end(
    tokens: list[str],
    markers: Iterable[str],
    *,
    start: int,
    stop: int,
) -> int:
    ends = [
        span_end
        for marker in markers
        for _, span_end in _phrase_spans(tokens, normalize_text(marker).split())
        if start < span_end <= stop
    ]
    return max(ends, default=-1)


def _first_marker_start(
    tokens: list[str],
    markers: Iterable[str],
    *,
    start: int,
    stop: int,
) -> int:
    starts = [
        span_start
        for marker in markers
        for span_start, span_end in _phrase_spans(tokens, normalize_text(marker).split())
        if start <= span_start and span_end <= stop
    ]
    return min(starts, default=-1)


def _is_possessive_first_person(tokens: list[str], index: int) -> bool:
    if index > 0 and _is_third_person_subject(tokens, index - 1):
        return True
    return (
        index > 1
        and tokens[index - 1] == "cua"
        and _is_third_person_subject(tokens, index - 2)
    )


def _span_has_first_person_owner(tokens: list[str], concept_start: int) -> bool:
    return _nearest_subject_owner(tokens, concept_start) is True


def _nearest_subject_owner(tokens: list[str], concept_start: int) -> bool | None:
    window_start = max(0, concept_start - 18)
    clause_boundaries = [
        index
        for index in range(window_start, concept_start)
        if tokens[index] in {CLAUSE_BOUNDARY, SOFT_CLAUSE_BOUNDARY}
    ]
    if clause_boundaries:
        window_start = max(clause_boundaries) + 1
    owners: list[tuple[int, bool]] = []
    for index in range(window_start, concept_start):
        token = tokens[index]
        if (
            token in FIRST_PERSON
            and not _is_possessive_first_person(tokens, index)
            and not _is_reported_first_person(tokens, index, window_start=window_start)
        ):
            owners.append((index, True))
        elif _is_third_person_subject(tokens, index):
            owners.append((index, False))
    return max(owners, key=lambda owner: owner[0])[1] if owners else None


def _is_third_person_subject(tokens: list[str], index: int) -> bool:
    """Disambiguate accent-folded subject words from bounded medical phrases."""

    token = tokens[index]
    # Accent folding makes several symptom tokens collide with subject words:
    # "mẹ"/"mề", "bạn"/"ban", and the noun in "khắp người". Keep the
    # exceptions phrase-bounded instead of weakening third-person detection.
    if token == "me" and index + 1 < len(tokens) and tokens[index + 1] == "day":
        return False
    if token == "ban" and (
        (index > 0 and tokens[index - 1] in {"phat", "noi"})
        or (index + 1 < len(tokens) and tokens[index + 1] == "noi")
    ):
        return False
    if token == "nguoi" and index > 0 and tokens[index - 1] == "khap":
        return False
    return token in THIRD_PERSON_SUBJECTS


def _is_reported_first_person(
    tokens: list[str],
    index: int,
    *,
    window_start: int,
) -> bool:
    report_positions = [
        position
        for position in range(max(window_start, index - 5), index)
        if tokens[position] in REPORTING_VERBS
    ]
    if not report_positions:
        return False
    report_position = max(report_positions)
    if tokens[report_position] == "noi" and QUOTE_BOUNDARY not in tokens[report_position:index]:
        return False
    return any(
        _is_third_person_subject(tokens, position)
        for position in range(max(window_start, report_position - 4), report_position)
    )


@lru_cache(maxsize=1)
def _canonical_medication_phrases() -> tuple[tuple[str, ...], ...]:
    """Lấy identity thuốc từ taxonomy owner và cầu nối biệt dược thương mại."""

    from src.knowledge.lexical_graph import EXTENDED_CLINICAL_BRAND_SYNONYMS

    normalizer = DrugEntityNormalizer()
    supported_types = {"drug_product", "active_ingredient", "drug_class"}
    phrases = {
        tuple(normalize_text(alias).split())
        for alias, cards in normalizer.alias_index.items()
        if alias
        and any(card.entity_type in supported_types for card in cards)
        and normalize_text(alias)
    }
    for _brand_display, aliases, _targets in EXTENDED_CLINICAL_BRAND_SYNONYMS:
        for alias in aliases:
            norm_alias = normalize_text(alias)
            if norm_alias:
                phrases.add(tuple(norm_alias.split()))
    phrases.add(("thuoc",))
    # Danh từ chung chỉ thuốc mà người bệnh hay dùng thay cho tên hoạt chất ("viên kháng
    # sinh bác sĩ kê"). Không thêm "viên" đứng riêng: bỏ dấu sẽ trùng "bệnh viện".
    for generic in ("khang sinh", "antibiotic", "antibiotics", "pill", "pills", "tablet"):
        phrases.add(tuple(generic.split()))
    # Dạng bào chế bôi ngoài da người bệnh gọi thay tên thuốc ("bôi kem trị mụn", "thoa
    # serum"). Chỉ thành event khi đi cùng động từ dùng/bôi/thoa trong MEDICATION_ACTIONS;
    # NHS coi khó thở xuất hiện đột ngột là cấp cứu bất kể đường dùng thuốc.
    for topical in ("kem", "serum", "gel", "cream", "san pham"):
        phrases.add(tuple(topical.split()))
    return tuple(sorted(phrases, key=lambda phrase: (-len(phrase), phrase)))


def _medication_spans(tokens: list[str]) -> list[tuple[int, int]]:
    return sorted(
        {
            span
            for phrase in _canonical_medication_phrases()
            for span in _phrase_spans(tokens, list(phrase))
        }
    )


def _medication_event_spans(tokens: list[str]) -> list[tuple[int, int]]:
    action_spans = [
        (normalize_text(action), *span)
        for action in MEDICATION_ACTIONS
        for span in _phrase_spans(tokens, normalize_text(action).split())
    ]
    events: set[tuple[int, int]] = set()
    for action, action_start, action_end in action_spans:
        if _medication_action_is_nonactual(tokens, action_start):
            continue
        for medication_start, medication_end in _medication_spans(tokens):
            gap = max(action_start, medication_start) - min(action_end, medication_end)
            bridge = (
                tokens[action_end:medication_start]
                if action_end <= medication_start
                else tokens[medication_end:action_start]
            )
            if action == "dung" and any(
                token in {"canh", "gan", "ben", "truoc", "doi"} for token in bridge
            ):
                continue
            max_gap = 4
            if max(0, gap) <= max_gap:
                events.add(
                    (min(action_start, medication_start), max(action_end, medication_end))
                )
    return sorted(events)


def _medication_action_is_nonactual(tokens: list[str], action_start: int) -> bool:
    prefix_start = max(0, action_start - 5)
    prefix = tokens[prefix_start:action_start]
    if NEGATION_TOKENS.intersection(prefix):
        return True
    return _latest_marker_end(
        tokens,
        (*HYPOTHETICAL_MARKERS, *PLANNED_EVENT_MARKERS),
        start=prefix_start,
        stop=action_start,
    ) >= 0


def _has_medication_identity(text: str) -> bool:
    return bool(_medication_spans(normalize_text(text).split()))


def _has_medication_symptom_relation(
    between_tokens: list[str],
    *,
    context_tokens: list[str],
    event_prefix_tokens: list[str],
    event_before_symptom: bool,
) -> bool:
    between = " ".join(between_tokens)
    context = " ".join(context_tokens)
    event_prefix_relation = _event_prefix_has_temporal_relation(event_prefix_tokens)
    between_relation = any(
        marker in between
        for marker in ("xong", "thi", "roi", "sau do", "bat dau", "den gio van", "lat sau")
    ) or (
        # Khoảng thời gian trôi qua sau khi dùng thuốc: "được 30 phút", "tầm 1 tiếng".
        re.search(r"\b\d+\s+(?:phut|tieng|gio|ngay)\b", between) is not None
    )
    if event_before_symptom:
        has_ordered_relation = event_prefix_relation or between_relation
    else:
        has_ordered_relation = any(
            marker in between
            for marker in ("sau khi", "sau luc", "tu sau", "bat dau")
        )
    context_without_ongoing = re.sub(r"\btu\s+(?:hom|toi)\s+qua\b", " ", context)
    has_historical_event = any(
        marker in context_without_ongoing
        for marker in ("hom qua", "toi qua", "truoc day", "tung")
    )
    if has_historical_event and not has_ordered_relation:
        return False
    crosses_clause = any(
        token in {CLAUSE_BOUNDARY, SOFT_CLAUSE_BOUNDARY}
        for token in between_tokens
    )
    if has_historical_event and crosses_clause and not between_relation:
        return False
    if CLAUSE_BOUNDARY in between_tokens and not has_ordered_relation:
        return False
    if event_before_symptom and "hom nay" in between and not has_ordered_relation:
        return False

    immediate_or_current = any(
        marker in context
        for marker in ("vua", "moi")
    )
    if not event_before_symptom:
        return has_ordered_relation
    return has_ordered_relation or immediate_or_current


def _event_prefix_has_temporal_relation(tokens: list[str]) -> bool:
    """Khớp relation marker ngay trước event, có thể xen một owner ngôi thứ nhất."""

    # "bắt đầu uống X" cũng là mốc khởi đầu: triệu chứng kể sau nó xảy ra sau khi dùng thuốc.
    # "từ hôm/từ khi/từ lúc uống X" cũng là mốc: triệu chứng kể sau xảy ra kể từ khi dùng thuốc.
    for marker in ("sau khi", "sau luc", "tu sau", "bat dau", "tu hom", "tu khi", "tu luc"):
        marker_tokens = marker.split()
        if tokens[-len(marker_tokens) :] == marker_tokens:
            return True
        if (
            len(tokens) > len(marker_tokens)
            and tokens[-1] in FIRST_PERSON
            and tokens[-len(marker_tokens) - 1 : -1] == marker_tokens
        ):
            return True
    return False


def _concept_spans(tokens: list[str], concept: Concept) -> list[tuple[int, int]]:
    """Vị trí xuất hiện của một concept: cụm liền nhau hoặc khái niệm ghép không thứ tự."""

    if isinstance(concept, str):
        return _phrase_spans(tokens, normalize_text(concept).split())
    group_spans = [
        sorted(
            {
                span
                for term in group
                for span in _phrase_spans(tokens, normalize_text(term).split())
            }
        )
        for group in concept.term_groups
    ]
    if not group_spans or any(not spans for spans in group_spans):
        return []
    boundaries = {CLAUSE_BOUNDARY, SOFT_CLAUSE_BOUNDARY}
    found: set[tuple[int, int]] = set()
    for candidate in product(*group_spans):
        ordered = sorted(candidate)
        # Các nhóm phải là những cụm tách biệt, liền kề nhau trong giới hạn max_gap.
        if any(nxt[0] < prev[1] for prev, nxt in zip(ordered, ordered[1:])):
            continue
        if any(nxt[0] - prev[1] > concept.max_gap for prev, nxt in zip(ordered, ordered[1:])):
            continue
        start, end = ordered[0][0], max(span[1] for span in ordered)
        if boundaries.intersection(tokens[start:end]):
            continue
        found.add((start, end))
    return sorted(found)


def _phrase_spans(tokens: list[str], phrase: Sequence[str]) -> list[tuple[int, int]]:
    target = list(phrase)
    if not target:
        return []
    width = len(target)
    return [
        (index, index + width)
        for index in range(0, len(tokens) - width + 1)
        if tokens[index : index + width] == target
    ]


def _phrase_ends(
    tokens: list[str],
    phrase: list[str],
    *,
    start: int,
    stop: int | None = None,
) -> list[int]:
    latest_start = len(tokens) - len(phrase) + 1
    upper = latest_start if stop is None else min(stop, latest_start)
    return [
        index + len(phrase)
        for index in range(start, max(start, upper))
        if tokens[index : index + len(phrase)] == phrase
    ]


__all__ = [
    "BREATHING_DIFFICULTY_CONCEPTS",
    "Concept",
    "UnorderedConcept",
    "contains_bounded_sequence",
    "has_active_symptom",
    "has_first_person_reference",
    "has_local_concept_groups",
    "has_medication_related_active_symptom",
    "split_topic_reset",
    "is_comparison_intent",
    "is_medication_management_intent",
    "is_prescription_execution_request",
    "normalize_text",
]
