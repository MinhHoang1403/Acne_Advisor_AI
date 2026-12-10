"""Các node điều phối workflow Agent từ request đến response.

Module nối các owner chuyên biệt: preparation, safety/exact cache, action model,
retrieval, evidence presence, generation, fallback, presentation và verifier.
Nó không tự triển khai Dense/BM25 hay nội dung prompt y khoa.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, cast

from src.agent.nodes.cache import cache_lookup_node, cache_store_node
from src.agent.nodes.fallback import generation_fallback_decision_node, safe_fallback_node
from src.agent.nodes.quality import answer_quality_node
from src.agent.nodes.reason import generate_answer_node
from src.agent.nodes.respond import finalize_response_node
from src.agent.action_decision import AGENT_DECISION_VERSION, select_agent_action
from src.agent.evidence_gate import evaluate_evidence_gate
from src.agent.action_policy import MAX_RETRIEVAL_ATTEMPTS
from src.agent.nodes.preparation import prepare_request_node
from src.agent.source_presentation import build_source_allowlist
from src.agent.safety_policy import evaluate_safety
from src.agent.semantic_signals import split_topic_reset
from src.agent.state import ClinicalState
from src.agent.stream_events import emit_stream_stage
from src.quality.safe_fallback import (
    fallback_reason_code_from_agent_reason,
    fallback_type_for_reason,
    sanitize_fallback_reason,
)
from src.retrieval.contracts import CanonicalQueryIdentity
from src.retrieval.service import retrieve_evidence


async def prepare_node(state: ClinicalState) -> dict[str, Any]:
    """Chuẩn hóa request và chỉ đưa conversation context hữu hạn vào state."""

    started = time.perf_counter()
    updates = await prepare_request_node(state)
    return {
        **updates,
        "performance_timings": {
            **(state.get("performance_timings") or {}),
            "prepare": round((time.perf_counter() - started) * 1000, 3),
        },
    }


async def guard_node(state: ClinicalState) -> dict[str, Any]:
    """Áp dụng safety override hẹp; nếu không khớp mới đọc exact cache."""

    emit_stream_stage("guard", "Đang kiểm tra an toàn & bộ nhớ đệm...")
    started = time.perf_counter()
    question = state.get("normalized_question") or state.get("user_question") or ""
    safety = evaluate_safety(
        question,
        conversation_history=state.get("conversation_history") or [],
    )
    if safety is not None:
        structured_decision = {
            "version": AGENT_DECISION_VERSION,
            "action": "generate",
            "retrieval_query": None,
            "missing_evidence": None,
            "reason_code": "evidence_sufficient",
            "direct_supporting_evidence_ids": list(safety.source_ids),
            "provider": "system",
            "model": None,
            "fallback_used": False,
            "model_decision": None,
            "topic_reset_applied": False,
            "validation_changed": False,
        }
        updates = {
            "safety_override": True,
            "safety_decision": {
                "rule_id": safety.rule_id,
                "severity": safety.severity,
                "action": safety.action,
                "source_ids": list(safety.source_ids),
                "source_urls": list(safety.source_urls),
            },
            "safety_severity": safety.severity,
            "draft_answer": safety.response,
            "sources": [],
            "source_allowlist": [],
            "actual_provider": "system",
            "actual_model": None,
            "agent_decision": structured_decision,
            "agent_decision_history": [
                {
                    "action": "generate",
                    "reason_code": "evidence_sufficient",
                    "retrieval_query": None,
                    "missing_evidence": None,
                    "retrieval_executions_used": 0,
                    "remaining_retrieval_budget": MAX_RETRIEVAL_ATTEMPTS,
                    "retry_requested": False,
                    "abstain": False,
                }
            ],
            "generation_invoked": False,
            "fallback_cache_eligible": False,
            "cache_reason": "deterministic_safety_override",
        }
    else:
        updates = await cache_lookup_node(state)
    return {
        **updates,
        "performance_timings": {
            **(state.get("performance_timings") or {}),
            "guard": round((time.perf_counter() - started) * 1000, 3),
        },
    }


async def decide_node(state: ClinicalState) -> dict[str, Any]:
    """Dùng một semantic decision owner cho mọi transition có lựa chọn."""

    if state.get("safety_override") or state.get("cache_hit"):
        return {"next_action": "finalize"}
    attempts_so_far = int(state.get("retrieval_attempt", 0) or 0)
    emit_stream_stage(
        "decide",
        "Đang thẩm định mức độ đầy đủ của bằng chứng..."
        if attempts_so_far > 0
        else "Đang phân tích câu hỏi...",
    )
    updates = _evidence_gate_decision(state) or await select_agent_action(state)
    decision = updates.get("agent_decision") or {}
    attempts_used = int(state.get("retrieval_attempt", 0) or 0)
    action = str(decision.get("action") or updates.get("next_action") or "abstain")
    decision_history = list(state.get("agent_decision_history") or [])
    evidence_traces = list(state.get("agent_decision_evidence_traces") or [])
    evidence_trace = decision.get("evidence_trace")
    if attempts_used > 0 and isinstance(evidence_trace, dict):
        evidence_traces.append(
            {
                **({"request_id": state["request_id"]} if state.get("request_id") else {}),
                "decision_index": len(decision_history) + 1,
                "attempt_index": attempts_used,
                "retrieval_attempts_used": attempts_used,
                **evidence_trace,
                "action": action,
                "reason_code": decision.get("reason_code"),
                "retrieval_query": decision.get("retrieval_query"),
                "missing_evidence": decision.get("missing_evidence"),
                "provider": decision.get("provider"),
                "model": decision.get("model"),
                "requested_provider": decision.get("requested_provider"),
                "requested_model": decision.get("requested_model"),
                "provider_fallback_attempted": bool(decision.get("fallback_chain")),
                "provider_fallback_used": bool(decision.get("fallback_used")),
                "fallback_reason_code": updates.get("fallback_reason_code"),
            }
        )
    return {
        **updates,
        "agent_decision_history": [
            *decision_history,
            {
                **({"request_id": state["request_id"]} if state.get("request_id") else {}),
                "action": action,
                "reason_code": decision.get("reason_code"),
                "retrieval_query": decision.get("retrieval_query"),
                "missing_evidence": decision.get("missing_evidence"),
                "retrieval_executions_used": attempts_used,
                "remaining_retrieval_budget": max(0, MAX_RETRIEVAL_ATTEMPTS - attempts_used),
                "retry_requested": action == "retry",
                "abstain": action == "abstain",
            },
        ],
        "agent_decision_evidence_traces": evidence_traces,
    }


def _evidence_gate_decision(state: ClinicalState) -> dict[str, Any] | None:
    """Đi thẳng sang ``generate`` sau lần truy hồi đầu khi cổng bằng chứng mở.

    Trả ``None`` (giữ quyết định LLM như cũ) khi chưa truy hồi, đã sang lần truy hồi bổ sung,
    truy hồi không ổn, hoặc cổng không mở. Quyết định giữ đúng hợp đồng ``generate`` /
    ``evidence_sufficient``; ``evidence_gate`` ghi lý do để truy vết. Không chọn tập đoạn hỗ
    trợ nên bước sinh dùng toàn bộ ngữ cảnh đã đóng gói.
    """

    if int(state.get("retrieval_attempt", 0) or 0) != 1 or state.get("retrieval_status") != "ok":
        return None
    question = str(
        state.get("standalone_question") or state.get("normalized_question") or state.get("user_question") or ""
    )
    reset = split_topic_reset(question)
    gate = evaluate_evidence_gate(reset[1] if reset else question, state.get("packed_context"))
    if not gate["passed"]:
        return None
    return {
        "next_action": "generate",
        "agent_decision": {
            "version": AGENT_DECISION_VERSION,
            "action": "generate",
            "retrieval_query": None,
            "missing_evidence": None,
            "reason_code": "evidence_sufficient",
            "direct_supporting_evidence_ids": None,
            "provider": "system",
            "model": None,
            "fallback_used": False,
            "model_decision": None,
            "topic_reset_applied": False,
            "validation_changed": False,
            "evidence_gate": gate,
        },
        "is_in_domain": True,
        "missing_evidence": None,
    }


async def retrieve_node(state: ClinicalState) -> dict[str, Any]:
    """Gọi evidence tool duy nhất và bảo toàn typed trace của lần retrieval.

    Cả ``retrieve`` và ``retry`` đi qua hàm này. Số lần thử được tăng trước khi
    gọi service và lưu cùng query/status/selected IDs để decision node kiểm soát
    vòng lặp, kể cả khi provider hoặc Qdrant trả lỗi.
    """

    attempt = state.get("retrieval_attempt", 0) + 1
    decision = state.get("agent_decision") or {}
    current_question = str(state.get("normalized_question") or state.get("user_question") or "")
    question = str(
        decision.get("retrieval_query")
        or state.get("retrieval_query")
        or state.get("standalone_question")
        or state.get("normalized_question")
        or ""
    ).strip()
    retry_reason = str(decision.get("reason_code") or "needs_evidence")
    rerank_query = question
    intended_query_identity = CanonicalQueryIdentity(
        current_question=current_question,
        acquisition_query=question,
        overall_rerank_query=rerank_query,
    )
    retained_candidates = list(state.get("retained_retrieval_candidates") or [])

    started = time.perf_counter()
    emit_stream_stage(
        "retrieve",
        "Đang tìm kiếm bổ sung trên kho tri thức y khoa..."
        if attempt > 1
        else "Đang tra cứu tài liệu y khoa (Dense + BM25 + GraphRAG)...",
    )
    try:
        payload = await retrieve_evidence.ainvoke(
            {
                "query": intended_query_identity.acquisition_query,
                "top_k": 9,
                "retained_retrieval_candidates": retained_candidates,
                "rerank_query": intended_query_identity.overall_rerank_query,
                "retrieval_attempt": attempt,
            }
        )
        metadata = payload.get("metadata") or {}
        raw_trace = metadata.get("retrieval_trace") or {}
        query_identity = CanonicalQueryIdentity(
            current_question=current_question,
            acquisition_query=str(raw_trace.get("query") or question),
            overall_rerank_query=str(raw_trace.get("rerank_query") or rerank_query),
        )
        trace = {
            **raw_trace,
            "query_identity": query_identity.model_dump(mode="json"),
            **({"request_id": state["request_id"]} if state.get("request_id") else {}),
        }
        status = metadata.get("retrieval_status") or (
            "ok" if payload.get("vector_contexts") else "no_evidence"
        )
        history_entry = {
            "attempt": attempt,
            "query": question,
            "query_identity": query_identity.model_dump(mode="json"),
            "status": status,
            "reason": retry_reason,
            "selected_ids": trace.get("selected_ids", []),
        }
        attempt_trace = _retrieval_attempt_trace(
            attempt=attempt,
            decision=decision,
            query_identity=query_identity,
            status=status,
            trace=trace,
            packed_context=metadata.get("packed_context"),
            request_id=state.get("request_id"),
        )
        return {
            "retrieval_attempt": attempt,
            "vector_contexts": payload.get("vector_contexts", []),
            "sources": payload.get("sources", []),
            "source_allowlist": build_source_allowlist(
                payload.get("sources", []),
                payload.get("vector_contexts", []),
            ),
            "retrieval_status": status,
            "retrieval_error": None,
            "retrieval_trace": trace,
            "packed_context": metadata.get("packed_context"),
            "query_identity": query_identity.model_dump(mode="json"),
            "retained_retrieval_candidates": metadata.get("retained_retrieval_candidates", []),
            "retry_history": [*(state.get("retry_history") or []), history_entry],
            "retrieval_attempt_traces": [
                *(state.get("retrieval_attempt_traces") or []),
                attempt_trace,
            ],
            "performance_timings": {
                **(state.get("performance_timings") or {}),
                f"retrieval_attempt_{attempt}": round((time.perf_counter() - started) * 1000, 3),
            },
        }
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        error = sanitize_fallback_reason(exc)
        manifest = state.get("pipeline_manifest") or {}
        failed_trace = {
            # Giữ đúng nhãn kiến trúc đang chạy ngay cả khi lần truy xuất này thất bại.
            "architecture": manifest.get("retrieval_architecture"),
            "error": error,
            "query_identity": intended_query_identity.model_dump(mode="json"),
            **({"request_id": state["request_id"]} if state.get("request_id") else {}),
        }
        attempt_trace = _retrieval_attempt_trace(
            attempt=attempt,
            decision=decision,
            query_identity=intended_query_identity,
            status="failed",
            trace=failed_trace,
            packed_context=None,
            request_id=state.get("request_id"),
        )
        return {
            "retrieval_attempt": attempt,
            "vector_contexts": [],
            "sources": [],
            "retrieval_status": "failed",
            "retrieval_error": error,
            "fallback_reason_code": "retrieval_unavailable",
            "retrieval_trace": failed_trace,
            "packed_context": None,
            "query_identity": intended_query_identity.model_dump(mode="json"),
            "retained_retrieval_candidates": retained_candidates,
            "retry_history": [
                *(state.get("retry_history") or []),
                {
                    "attempt": attempt,
                    "query": question,
                    "query_identity": intended_query_identity.model_dump(mode="json"),
                    "status": "failed",
                    "reason": retry_reason,
                    "error": error,
                },
            ],
            "retrieval_attempt_traces": [
                *(state.get("retrieval_attempt_traces") or []),
                attempt_trace,
            ],
        }


def _retrieval_attempt_trace(
    *,
    attempt: int,
    decision: dict[str, Any],
    query_identity: CanonicalQueryIdentity,
    status: str,
    trace: dict[str, Any],
    packed_context: Any,
    request_id: str | None,
) -> dict[str, Any]:
    """Preserve one bounded retrieval execution for internal diagnostics."""

    packed = packed_context if isinstance(packed_context, dict) else {}
    return {
        **({"request_id": request_id} if request_id else {}),
        "attempt_index": attempt,
        "initiating_action": decision.get("action"),
        "initiating_reason": decision.get("reason_code"),
        "current_question": query_identity.current_question,
        "acquisition_query": query_identity.acquisition_query,
        "overall_rerank_query": query_identity.overall_rerank_query,
        # LEGACY_COMPATIBILITY: these names retain their previous values.
        "retrieval_query": query_identity.acquisition_query,
        "normalized_retrieval_query": trace.get("query") or query_identity.acquisition_query,
        "rerank_query": trace.get("rerank_query") or query_identity.overall_rerank_query,
        "legacy_field_mappings": {
            "retrieval_query": "acquisition_query",
            "rerank_query": "overall_rerank_query",
            "retry_history.query": "acquisition_query",
        },
        "status": status,
        "channels": dict(trace.get("channels") or {}),
        "candidate_trace": dict(trace.get("candidate_trace") or {}),
        "retry_evidence": dict(trace.get("retry_evidence") or {}),
        "packed_evidence": _evidence_identity_trace(packed.get("items") or []),
        "packer": dict(trace.get("packer") or {}),
        "warnings": list(trace.get("warnings") or []),
        "error": trace.get("error"),
    }


def _evidence_identity_trace(items: list[Any]) -> list[dict[str, Any]]:
    """Return only provenance identifiers used to build a packed evidence block."""

    result: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        payload = item.get("payload") if isinstance(item.get("payload"), dict) else item
        section_path = payload.get("section_path")
        section = payload.get("header") or (
            section_path[-1] if isinstance(section_path, list) and section_path else None
        )
        result.append(
            {
                "item_id": item.get("item_id") or item.get("id") or payload.get("chunk_id"),
                "source_id": payload.get("source_id")
                or payload.get("source_path")
                or payload.get("source_file")
                or payload.get("document_id"),
                "section": section,
            }
        )
    return result


async def assess_evidence_node(state: ClinicalState) -> dict[str, Any]:
    """Kiểm tra evidence có text + source identity, không chấm semantic quality.

    ``usable=True`` chỉ có nghĩa item có nội dung và provenance tối thiểu. Nó
    không chứng minh source trả lời đủ câu hỏi, không xác nhận claim và không
    đánh giá medical truth; model action selector xử lý mức liên quan ngữ nghĩa.
    """

    usable: list[dict[str, Any]] = []
    source_ids: list[str] = []
    for context in state.get("vector_contexts") or []:
        text = str(context.get("text") or context.get("content") or "").strip()
        source_id = str(
            context.get("source_id")
            or context.get("source_path")
            or context.get("source_file")
            or context.get("document_id")
            or ""
        ).strip()
        if text and source_id:
            usable.append(context)
            source_ids.append(source_id)

    evidence_usable = bool(usable)
    reason = (
        "provenance_complete_evidence_available"
        if evidence_usable
        else "no_provenance_complete_evidence"
    )
    availability = {
        "usable": evidence_usable,
        "assessment_kind": "provenance_complete_evidence_presence",
        "reason": reason,
        "usable_items": len(usable),
        "source_ids": list(dict.fromkeys(source_ids)),
        "attempt": state.get("retrieval_attempt", 0),
        "max_attempts": MAX_RETRIEVAL_ATTEMPTS,
    }
    return {
        "evidence_availability": availability,
        # LEGACY_COMPATIBILITY: ActionDecision still consumes this field unchanged.
        "evidence_assessment": availability,
    }


async def generate_node(state: ClinicalState) -> dict[str, Any]:
    """Sinh một lần từ packed evidence rồi quyết định fallback cho provider output."""

    emit_stream_stage("generate", "Đang tổng hợp câu trả lời từ tài liệu y khoa...")
    generated = await generate_answer_node(state)
    generation_metadata = {
        "generation_invoked": True,
        "generation_provider": generated.get("actual_provider"),
        "generation_model": generated.get("actual_model"),
    }
    merged: dict[str, Any] = {**state, **generated}
    decision = await generation_fallback_decision_node(cast(ClinicalState, merged))
    merged.update(decision)
    if decision.get("fallback_applied"):
        return {
            **generated,
            **decision,
            **(await safe_fallback_node(cast(ClinicalState, merged))),
            **generation_metadata,
        }
    return {**generated, **decision, **generation_metadata}


async def abstain_node(state: ClinicalState) -> dict[str, Any]:
    """Tạo safe abstention rõ ràng khi retrieval budget không cho đủ evidence."""

    retrieval_error = state.get("retrieval_error")
    decision_reason = str((state.get("agent_decision") or {}).get("reason_code") or "")
    # Related context is not sufficient support for the requested proposition.
    # The decision owner's abstention must remain a non-generation transition.
    reason_code = state.get("fallback_reason_code") or (
        "retrieval_unavailable"
        if retrieval_error
        else fallback_reason_code_from_agent_reason(decision_reason)
    )
    fallback_type = fallback_type_for_reason(reason_code)  # type: ignore[arg-type]
    reason = (
        retrieval_error
        or {
            "provider_unavailable": "The configured action provider was unavailable.",
            "out_of_scope": "The request is outside the supported acne-information scope.",
            "insufficient_evidence": "Bounded retrieval did not establish sufficient evidence.",
            "cannot_safely_proceed": "The bounded Agent could not establish a legal safe transition.",
            "retrieval_unavailable": "The retrieval service was unavailable.",
            "generation_unavailable": "The generation provider was unavailable.",
        }[reason_code]
    )
    fallback_state = cast(ClinicalState, {
        **state,
        "fallback_applied": True,
        "fallback_type": fallback_type,
        "fallback_reason": reason,
        "fallback_reason_code": reason_code,
        "fallback_cache_eligible": False,
    })
    return {
        **(await safe_fallback_node(fallback_state)),
        "generation_invoked": False,
        "generation_provider": None,
        "generation_model": None,
    }


async def finalize_node(state: ClinicalState) -> dict[str, Any]:
    """Áp dụng presentation, verifier và exact cache theo thứ tự."""

    emit_stream_stage("finalize", "Đang kiểm chứng trích dẫn & định dạng...")
    started = time.perf_counter()
    updates = await finalize_response_node(state)
    quality = await answer_quality_node(cast(ClinicalState, {**state, **updates}))
    updates.update(quality)
    cache = await cache_store_node(cast(ClinicalState, {**state, **updates}))
    updates.update(cache)
    updates["performance_timings"] = {
        **(state.get("performance_timings") or {}),
        **(updates.get("performance_timings") or {}),
        "finalize": round((time.perf_counter() - started) * 1000, 3),
    }
    return updates


__all__ = [
    "MAX_RETRIEVAL_ATTEMPTS",
    "abstain_node",
    "assess_evidence_node",
    "decide_node",
    "finalize_node",
    "generate_node",
    "guard_node",
    "prepare_node",
    "retrieve_node",
]
