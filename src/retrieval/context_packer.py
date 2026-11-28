"""Đóng gói whole-chunk evidence theo supplied relevance order.

Input đã được ``src/retrieval/service.py`` sắp theo rerank hoặc RRF fallback.
Packer giữ thứ tự đó, loại candidate thiếu identity/text hoặc trùng identity,
giới hạn số item và tổng ký tự, đồng thời giữ provenance cho citation.

Module này không rerank, không chọn treatment và không xác minh medical truth.
Muốn đổi item/character budget hãy bắt đầu từ cấu hình trong retrieval service;
muốn đổi quy tắc whole-chunk admission hãy đọc ``pack_context()``.
"""

from __future__ import annotations

from typing import Any

from src.retrieval.contracts import (
    RETRIEVAL_CONTEXT_MAX_CHARS_DEFAULT,
    ContextItem,
    NormalizedQuery,
    PackedContext,
    RetrievedCandidate,
)


def pack_context(
    normalized_query: NormalizedQuery,
    candidates: list[RetrievedCandidate],
    max_items: int = 9,
    max_chars: int = RETRIEVAL_CONTEXT_MAX_CHARS_DEFAULT,
) -> PackedContext:
    """Đóng gói nguyên candidate mà không đổi supplied relevance order.

    ``max_items`` và ``max_chars`` là giới hạn tài nguyên, không phải relevance
    heuristic. Mỗi item được chọn vẫn giữ point, chunk, document và source
    identifiers trong payload.
    """

    item_limit = max(1, max_items)
    char_limit = max(256, max_chars)
    selected: list[ContextItem] = []
    warnings: list[str] = []
    dropped: list[dict[str, Any]] = []
    not_examined: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    rendered_chars = 0

    ordering = (
        "rerank_rank"
        if any(item.rerank_rank is not None for item in candidates)
        else "rrf_rank"
    )
    # Không cắt medical evidence vì phần bị cắt có thể chứa qualifier/negation.
    # Candidate không vừa bị bỏ nguyên khối và scan tiếp để item nhỏ hơn vẫn vào.
    for candidate_index, candidate in enumerate(candidates):
        if len(selected) >= item_limit:
            not_examined.extend(
                {
                    "candidate_id": remaining.candidate_id.strip(),
                    "reason": "item_limit_reached",
                }
                for remaining in candidates[candidate_index:]
            )
            break
        candidate_id = candidate.candidate_id.strip()
        text = candidate.text.strip()
        if not candidate_id or not text:
            dropped.append({"candidate_id": candidate_id, "reason": "missing_id_or_text"})
            continue
        if candidate_id in seen_ids:
            dropped.append({"candidate_id": candidate_id, "reason": "duplicate_id"})
            continue

        index = len(selected) + 1
        block = _render_block(candidate, index)
        separator = 2 if selected else 0
        remaining = char_limit - rendered_chars - separator
        if remaining <= 0:
            dropped.append({"candidate_id": candidate_id, "reason": "character_limit"})
            continue
        if len(block) > remaining:
            dropped.append({"candidate_id": candidate_id, "reason": "character_limit"})
            continue

        selected.append(
            ContextItem(
                item_id=candidate_id,
                role="medical_evidence",
                text=text,
                payload=_provenance_payload(candidate.payload),
                score=candidate.score,
                fused_score=candidate.fused_score,
                rerank_score=candidate.rerank_score,
                rerank_rank=candidate.rerank_rank,
                rank=candidate.rank,
                matched_metadata={},
                reason=ordering,
            )
        )
        seen_ids.add(candidate_id)
        rendered_chars += len(block) + separator

    if not selected:
        warnings.append("No usable source evidence was available for the prompt.")

    context_text = "\n\n".join(
        _render_block_from_item(item, index) for index, item in enumerate(selected, 1)
    )
    if len(context_text) > char_limit:
        raise AssertionError("Whole-chunk packing exceeded its character limit.")

    return PackedContext(
        original_query=normalized_query.original_query,
        items=selected,
        context_text=context_text,
        chunk_items_count=len(selected),
        warnings=warnings,
        debug={
            "limits": {"max_items": item_limit, "max_chars": char_limit},
            "selected_ids": [item.item_id for item in selected],
            "dropped": dropped,
            "not_examined": not_examined,
            "ordering": ordering,
        },
    )


def packed_context_to_response_contexts(packed_context: PackedContext) -> list[dict[str, Any]]:
    """Chuyển packed evidence sang shape dùng chung bởi API và prompt builder."""

    contexts: list[dict[str, Any]] = []
    for item in packed_context.items:
        payload = dict(item.payload)
        payload.update(
            {
                "id": item.item_id,
                "text": item.text,
                "content": item.text,
                "score": item.fused_score if item.fused_score is not None else item.score,
                "rrf_score": item.fused_score,
                "rerank_score": item.rerank_score,
                "rerank_rank": item.rerank_rank,
                "rank": item.rank,
                "retrieval_source": "chunk",
                "context_role": "medical_evidence",
                "context_pack_reason": item.reason,
            }
        )
        contexts.append(payload)
    return contexts


def _render_block(candidate: RetrievedCandidate, index: int) -> str:
    item = ContextItem(
        item_id=candidate.candidate_id,
        role="medical_evidence",
        text=candidate.text.strip(),
        payload=_provenance_payload(candidate.payload),
        score=candidate.score,
        fused_score=candidate.fused_score,
        rerank_score=candidate.rerank_score,
        rerank_rank=candidate.rerank_rank,
        rank=candidate.rank,
        reason="rerank_rank" if candidate.rerank_rank is not None else "rrf_rank",
    )
    return _render_block_from_item(item, index)


def _render_block_from_item(item: ContextItem, index: int) -> str:
    return f"{_render_header(item.payload, item.item_id, index)}\n{item.text.strip()}"


def _render_header(payload: dict[str, Any], item_id: str, index: int) -> str:
    source_id = _source_id(payload) or "unknown"
    chunk_id = str(payload.get("chunk_id") or item_id)
    fields = [f"Evidence {index}", f"source={source_id}", f"chunk={chunk_id}"]
    fields.extend(f"{key}={value}" for key, value in _local_scope_fields(payload))
    return f"[{' | '.join(fields)}]"


def _local_scope_fields(payload: dict[str, Any]) -> list[tuple[str, str]]:
    """Expose only bounded attribution fields already present on the chunk."""

    section_path = payload.get("section_path")
    section = payload.get("header")
    if not section and isinstance(section_path, list) and section_path:
        section = section_path[-1]
    values = (
        ("section", section),
        ("drug_product", payload.get("drug_product")),
        ("active_ingredient", payload.get("active_ingredient")),
        ("drug_class", payload.get("drug_class")),
    )
    return [(key, rendered) for key, value in values if (rendered := _bounded_header_value(value))]


def _bounded_header_value(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        text = ", ".join(str(item) for item in value if str(item).strip())
    else:
        text = str(value or "")
    cleaned = " ".join(text.replace("|", "/").split())
    if len(cleaned) <= 120:
        return cleaned
    window = cleaned[:120]
    for sep in (", ", " "):
        cut = window.rfind(sep)
        if cut >= 40:
            return window[:cut].rstrip(",; ")
    return window


def _source_id(payload: dict[str, Any]) -> str:
    return str(
        payload.get("source_id")
        or payload.get("source_path")
        or payload.get("source_file")
        or payload.get("document_id")
        or ""
    ).strip()


def _provenance_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Giữ provenance/metadata nhưng không nhân đôi document body không giới hạn."""

    body_keys = {"text", "content", "page_content"}
    return {key: value for key, value in payload.items() if key not in body_keys}


__all__ = ["pack_context", "packed_context_to_response_contexts"]
