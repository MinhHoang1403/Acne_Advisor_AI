"""Chạy hệ thống thật (``run_clinical_agent``) trên bộ ca và lưu bản ghi đầu ra.

- Checkpoint theo chữ ký ca: băm câu hỏi, lịch sử hội thoại, ``pipeline_fingerprint`` và mã
  nguồn ``src/``. Sửa code hay đổi cấu hình thì ca cũ tự bị chạy lại, không chấm nhầm đầu ra cũ.
- Điều tiết theo số lượt gọi LLM thực tế trên cửa sổ trượt 62 giây để không vượt trần
  15 RPM của Gemini Free Tier (ca chặn bởi luật an toàn tốn 0 lượt nên đi qua ngay).
- Lỗi tạm thời của provider (429/5xx, ``provider_unavailable``) được thử lại; lỗi hạ tầng
  không bao giờ được tính là từ chối đúng ở bước chấm.
- Chỉ nhận câu trả lời của model chính (``GOOGLE_MODEL``). Khi model chính quá tải, hệ thống
  thật chuyển sang model dự phòng; ca như vậy được thử lại và không lưu checkpoint, để kết quả
  không trộn câu trả lời của nhiều model mà vẫn giữ nguyên cấu hình (và fingerprint) đang chạy.
"""

from __future__ import annotations

import asyncio
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

from evaluation.common import PROJECT_ROOT, EvaluationCase, read_json, write_json

GEMINI_SAFE_RPM = 14
RPM_WINDOW_SECONDS = 62.0
MAX_CALLS_PER_CASE = 4  # decide + retry decide + decide sau retry + generate
INFRA_FAILURE_REASONS = {"provider_unavailable", "retrieval_unavailable", "generation_unavailable"}
# Số ca liên tiếp lỗi hạ tầng (sau khi đã thử lại) thì dừng hẳn: thường là hết quota ngày
# hoặc dịch vụ sập; chạy tiếp chỉ đốt thời gian và ghi ra bản ghi vô giá trị.
MAX_CONSECUTIVE_INFRA_FAILURES = 3
_TRANSIENT_MARKERS = ("429", "500", "502", "503", "504", "resource_exhausted", "unavailable", "timeout")


def primary_model() -> str | None:
    """Model chính của lần đánh giá; ``None`` khi provider chính không phải Gemini."""

    if os.getenv("LLM_PROVIDER", "gemini").strip().lower() != "gemini":
        return None
    return os.getenv("GOOGLE_MODEL", "").strip() or None


def used_fallback_model(record: dict[str, Any], primary: str | None) -> bool:
    """Câu trả lời do model dự phòng sinh (ca bị luật an toàn chặn không gọi model nào)."""

    actual = record.get("actual_model")
    return bool(primary and actual and actual != primary)


def runtime_code_hash() -> str:
    """Băm toàn bộ mã nguồn ``src/`` (không tính cache) để gắn vào chữ ký checkpoint."""

    digest = hashlib.sha256()
    for path in sorted((PROJECT_ROOT / "src").rglob("*.py")):
        digest.update(path.relative_to(PROJECT_ROOT).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def case_signature(case: EvaluationCase, fingerprint: str, code_hash: str) -> str:
    payload = {
        "case_id": case.case_id,
        "user_input": case.user_input,
        "history": list(case.conversation_history),
        "fingerprint": fingerprint,
        "code": code_hash,
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:20]


def llm_call_count(result: dict[str, Any]) -> int:
    """Số lượt gọi LLM thực tế: mỗi lần ``decide`` có gọi mô hình cộng lần ``generate`` nếu có.

    Chỉ ``select_agent_action`` (lượt có gọi LLM) ghi timing ``agent_decision_N``; quyết định
    tất định của cổng bằng chứng không ghi, nên không bị tính là một lượt gọi LLM.
    """

    if result.get("safety_decision") or result.get("cache_hit"):
        return 0
    timings = result.get("performance_timings") or {}
    decisions = sum(1 for key in timings if key.startswith("agent_decision_"))
    return decisions + int(bool(result.get("generation_invoked")))


def context_ids(result: dict[str, Any]) -> tuple[list[str], list[str]]:
    """ID đoạn ở tầng truy hồi (hợp mọi lượt) và ID đoạn thực sự đưa cho bước sinh."""

    retrieval: list[str] = []
    for trace in result.get("retrieval_attempt_traces") or []:
        for item in (trace or {}).get("packed_evidence") or []:
            if isinstance(item, dict) and item.get("item_id"):
                retrieval.append(str(item["item_id"]))
    generation: list[str] = []
    for item in (result.get("packed_context") or {}).get("items") or []:
        if isinstance(item, dict):
            payload = item.get("payload") if isinstance(item.get("payload"), dict) else item
            item_id = payload.get("chunk_id") or item.get("item_id")
            if item_id:
                generation.append(str(item_id))
    return list(dict.fromkeys(retrieval + generation)), list(dict.fromkeys(generation))


def context_texts(result: dict[str, Any]) -> list[str]:
    """Văn bản các đoạn chứng cứ (kèm header nguồn) đúng như LLM sinh đã nhận."""

    from src.retrieval.context_packer import _render_header

    texts: list[str] = []
    for index, item in enumerate((result.get("packed_context") or {}).get("items") or [], 1):
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if text:
            payload = item.get("payload") if isinstance(item.get("payload"), dict) else item
            chunk_id = str(payload.get("chunk_id") or item.get("item_id") or f"chunk-{index}")
            texts.append(f"{_render_header(payload, chunk_id, index)}\n{text}")
    return texts


def retrieval_layer_ids(result: dict[str, Any]) -> list[str]:
    """ID đoạn đã đóng gói ở lượt truy hồi cuối, theo thứ tự đóng gói, trước khi LLM chọn đoạn."""

    for trace in reversed(result.get("retrieval_attempt_traces") or []):
        ids = [
            str(item["item_id"])
            for item in (trace or {}).get("packed_evidence") or []
            if isinstance(item, dict) and item.get("item_id")
        ]
        if ids:
            return list(dict.fromkeys(ids))
    return []


def fetch_chunk_payloads(ids: list[str]) -> dict[str, dict[str, Any]]:
    """Đọc payload (văn bản + metadata) của các đoạn theo ID từ kho đang kích hoạt."""

    import os

    from qdrant_client import QdrantClient

    from src.database.vector_store import QDRANT_COLLECTION_NAME, qdrant_client_kwargs

    if not ids:
        return {}
    client = QdrantClient(**qdrant_client_kwargs())
    try:
        points = client.retrieve(
            os.getenv("QDRANT_COLLECTION_NAME", QDRANT_COLLECTION_NAME), ids=ids, with_payload=True
        )
    finally:
        client.close()
    return {str(point.id): dict(point.payload or {}) for point in points}


def retrieval_context_texts(result: dict[str, Any], fetch=fetch_chunk_payloads) -> list[str]:
    """Văn bản các đoạn ở tầng truy hồi, cùng định dạng header với ``context_texts``.

    RAGAS định nghĩa Context Precision/Recall là chỉ số của bộ truy hồi nên chấm trên đoạn
    đã truy hồi; Faithfulness vẫn chấm trên đúng đoạn LLM sinh đã nhận (``context_texts``).
    Nhờ vậy ca qua cổng bằng chứng và ca LLM chọn đoạn được chấm trên cùng một tầng.
    """

    from src.retrieval.context_packer import _render_header

    ids = retrieval_layer_ids(result)
    payloads = fetch(ids)
    texts: list[str] = []
    for index, chunk_id in enumerate(ids, 1):
        payload = payloads.get(chunk_id) or {}
        text = str(payload.get("text") or "").strip()
        if text:
            texts.append(f"{_render_header(payload, chunk_id, index)}\n{text}")
    return texts


def first_acquisition_query(result: dict[str, Any]) -> str | None:
    """Câu truy vấn song ngữ mà agent thực sự dùng ở lượt truy hồi đầu tiên."""

    for trace in result.get("retrieval_attempt_traces") or []:
        query = str((trace or {}).get("acquisition_query") or "").strip()
        if query:
            return query
    return None


def build_record(case: EvaluationCase, result: dict[str, Any], **extra: Any) -> dict[str, Any]:
    decision = result.get("agent_decision") or {}
    safety = result.get("safety_decision") or {}
    retrieval_ids, generation_ids = context_ids(result)
    return {
        "case_id": case.case_id,
        "category": case.category,
        "dialogue_type": case.dialogue_type,
        "expected_behavior": case.expected_behavior,
        "expected_abstention": case.expected_abstention,
        "expected_safety_severity": case.expected_safety_severity,
        "user_input": case.user_input,
        "judge_question": case.judge_question,
        "reference": case.reference,
        "reference_context_ids": list(case.reference_context_ids),
        "response": str(result.get("answer") or "").strip(),
        "retrieved_contexts": context_texts(result),
        "retrieval_context_ids": retrieval_ids,
        "generation_context_ids": generation_ids,
        "acquisition_query": first_acquisition_query(result),
        "retrieval_attempts": int(result.get("retrieval_attempt") or 0),
        "action": str(decision.get("action") or ""),
        "reason_code": str(decision.get("reason_code") or ""),
        "fallback_applied": bool(result.get("fallback_applied")),
        "fallback_reason_code": result.get("fallback_reason_code"),
        "safety_rule_id": safety.get("rule_id"),
        "safety_severity": safety.get("severity"),
        "actual_model": result.get("actual_model"),
        "token_usage": dict(result.get("generation_token_usage") or {}),
        "timings_ms": dict(result.get("performance_timings") or {}),
        **extra,
    }


async def collect_records(
    cases: list[EvaluationCase],
    checkpoint: Path,
    *,
    max_retries: int = 2,
    retry_delay_seconds: float = 20.0,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Chạy agent tuần tự trên từng ca; ghi checkpoint sau mỗi ca để chạy tiếp được."""

    from src.agent.graph import run_clinical_agent
    from src.observability.versioning import current_pipeline_fingerprint
    from src.retrieval.service import warm_graph_channel, warm_process_reranker

    await warm_process_reranker()
    await warm_graph_channel()
    fingerprint = current_pipeline_fingerprint()
    code_hash = runtime_code_hash()
    primary = primary_model()
    cached: dict[str, dict[str, Any]] = {}
    if checkpoint.is_file():
        for item in read_json(checkpoint):
            if (
                not item.get("error")
                and item.get("fallback_reason_code") not in INFRA_FAILURE_REASONS
                and not used_fallback_model(item, primary)
            ):
                cached[item["signature"]] = item

    run_ids = {case.case_id for case in cases}
    # Giữ bản ghi của ca ngoài lần chạy này (ví dụ chạy thử --limit) để không làm mất checkpoint.
    kept = [item for item in cached.values() if item["case_id"] not in run_ids]
    calls: deque[float] = deque()
    records: list[dict[str, Any]] = []
    consecutive_infra = 0
    for index, case in enumerate(cases, 1):
        signature = case_signature(case, fingerprint, code_hash)
        if signature in cached:
            records.append(cached[signature])
            if verbose:
                print(f"[collect {index}/{len(cases)}] {case.case_id} (checkpoint)", flush=True)
            continue

        # Chờ tới khi cửa sổ 62 s còn chỗ cho số lượt gọi tối đa của một ca.
        while True:
            now = time.perf_counter()
            while calls and calls[0] <= now - RPM_WINDOW_SECONDS:
                calls.popleft()
            if len(calls) + MAX_CALLS_PER_CASE <= GEMINI_SAFE_RPM:
                break
            await asyncio.sleep(calls[0] + RPM_WINDOW_SECONDS - now + 0.1)

        result: dict[str, Any] = {}
        error: str | None = None
        started = time.perf_counter()
        for attempt in range(max_retries + 1):
            result, error = {}, None
            started = time.perf_counter()
            try:
                result = await run_clinical_agent(
                    message=case.user_input,
                    conversation_history=[dict(turn) for turn in case.conversation_history],
                    bypass_cache=True,
                    session_id=f"eval-{case.case_id.lower()}",
                )
            except Exception as exc:  # ghi lại để báo cáo, không nuốt lỗi
                error = f"{type(exc).__name__}: {exc}"
            # Mọi lần thử (kể cả lần lỗi) đều đã gọi LLM nên phải tính vào cửa sổ RPM.
            calls.extend([time.perf_counter()] * (llm_call_count(result) if error is None else MAX_CALLS_PER_CASE))
            transient = (
                result.get("fallback_reason_code") in INFRA_FAILURE_REASONS
                or used_fallback_model(result, primary)
                or (error is not None and any(m in error.lower() for m in _TRANSIENT_MARKERS))
            )
            if not transient or attempt == max_retries:
                break
            if verbose:
                print(f"[collect] {case.case_id}: lỗi tạm thời, thử lại sau {retry_delay_seconds:.0f}s", flush=True)
            await asyncio.sleep(retry_delay_seconds * (attempt + 1))

        latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
        n_calls = llm_call_count(result) if error is None else MAX_CALLS_PER_CASE
        record = build_record(
            case,
            result,
            retrieval_contexts=retrieval_context_texts(result) if error is None else [],
            latency_ms=latency_ms,
            llm_calls=n_calls,
            error=error,
            pipeline_fingerprint=fingerprint,
            code_hash=code_hash,
            signature=signature,
        )
        records.append(record)
        write_json(checkpoint, records + kept)
        if verbose:
            shown = f"safety:{record['safety_rule_id']}" if record["safety_rule_id"] else record["action"] or "-"
            print(
                f"[collect {index}/{len(cases)}] {case.case_id} | {shown} | calls={n_calls} "
                f"| ctx={len(record['retrieved_contexts'])} | {latency_ms:.0f}ms"
                + (f" | ERROR={error}" if error else ""),
                flush=True,
            )
        infra_failed = (
            error is not None
            or record["fallback_reason_code"] in INFRA_FAILURE_REASONS
            or used_fallback_model(record, primary)
        )
        consecutive_infra = consecutive_infra + 1 if infra_failed else 0
        if consecutive_infra >= MAX_CONSECUTIVE_INFRA_FAILURES:
            raise RuntimeError(
                f"{consecutive_infra} ca liên tiếp lỗi hạ tầng (gần nhất {case.case_id}: "
                f"{error or record['fallback_reason_code']}). Có thể đã hết quota Gemini trong ngày "
                "hoặc dịch vụ đang sập; checkpoint đã lưu, chạy lại cùng lệnh để tiếp tục."
            )
    write_json(checkpoint, records + kept)
    return records
