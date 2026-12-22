"""API hỏi đáp: ``POST /chat`` và ``POST /chat/stream`` (SSE).

Validate request, khóa chống gửi trùng theo phiên, gọi ``run_clinical_agent``, map lỗi
resilience sang HTTP, đóng gói metadata/nguồn cho frontend và lưu lịch sử PostgreSQL
(khách: giữ tạm trong Redis). Retrieval/generation/safety thuộc các module phía dưới;
file này không tự chấm bằng chứng hay sinh câu trả lời.
"""

import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
import math
import os
import time
import uuid
from typing import Any, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from src.agent.graph import run_clinical_agent
from src.agent.source_presentation import build_source_metadata, display_names_for_sources
from src.agent.stream_events import bind_chat_stream_queue, reset_chat_stream_scope
from src.agent.text_encoding import repair_mojibake
from src.api.schemas import ChatCacheMetadata, ChatHistoryMessage, ChatMetadata, ChatRequest, ChatResponse
from src.auth import guest_transcript
from src.auth.identity import (
    Principal,
    ensure_model_allowed,
    get_chat_principal,
    release_guest_question,
    reserve_guest_question,
)
from src.observability.langfuse_sink import begin_langfuse_request
from src.observability.trace_exporter import emit_request_completion
from src.observability.versioning import get_answer_cache_version
from src.quality.safe_fallback import fallback_reason_label
from src.resilience.exceptions import (
    AgentTimeoutError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RetryExhaustedError,
    RuntimeResilienceError,
    StageTimeoutError,
)

logger = logging.getLogger(__name__)
router = APIRouter()

# Đây là input/resource limits, không phải ngưỡng confidence y khoa.
MAX_MESSAGE_CHARS = int(os.getenv("MAX_MESSAGE_CHARS", 500))
MAX_CONVERSATION_HISTORY_MESSAGES = int(os.getenv("MAX_CONVERSATION_HISTORY_MESSAGES", 10))
MAX_HISTORY_MESSAGE_CHARS = int(os.getenv("MAX_HISTORY_MESSAGE_CHARS", 1000))
CACHE_ANSWER_VERSION = get_answer_cache_version()

# Lock chỉ có phạm vi một process; API_WORKERS phải được cân nhắc nếu cần khóa phân tán.
active_requests = set()
active_request_ids: set[str] = set()


def _http_status_for_resilience_error(exc: RuntimeResilienceError) -> int:
    if isinstance(exc, (AgentTimeoutError, StageTimeoutError, ProviderTimeoutError)):
        return 504
    if isinstance(exc, (ProviderUnavailableError, RetryExhaustedError)):
        return 503
    return 503


def _safe_resilience_detail(exc: RuntimeResilienceError) -> dict[str, Any]:
    code = getattr(exc, "error_code", "runtime_resilience_error")
    retryable = bool(getattr(exc, "retryable", True))
    if isinstance(exc, AgentTimeoutError):
        message = "Yêu cầu xử lý quá thời gian cho phép. Vui lòng thử lại sau ít phút."
    elif isinstance(exc, StageTimeoutError):
        message = "Một bước xử lý mất quá nhiều thời gian. Vui lòng thử lại sau."
    elif isinstance(exc, ProviderTimeoutError):
        message = "Dịch vụ tạo câu trả lời phản hồi quá chậm. Vui lòng thử lại."
    else:
        message = "Dịch vụ tạo câu trả lời hiện chưa khả dụng. Vui lòng thử lại sau."
    return {
        "code": code,
        "message": message,
        "retryable": retryable,
        "error_type": exc.__class__.__name__,
    }


def _repair_history_messages(messages: list["ChatHistoryMessage"]) -> list["ChatHistoryMessage"]:
    for msg in messages:
        msg.content = repair_mojibake(msg.content)
    return messages


def _chat_metadata_identity(
    result: dict[str, Any],
    request: ChatRequest,
    default_model: str,
) -> tuple[str, Optional[str]]:
    provider = result.get("actual_provider") or request.llm_provider or "gemini"
    if provider == "system" and result.get("actual_model") is None:
        return provider, None
    return provider, result.get("actual_model") or request.llm_model or default_model


def _response_origin(result: dict[str, Any], is_in_domain: Optional[bool]) -> str:
    if result.get("cache_hit"):
        return "cache"
    if result.get("safety_override") or result.get("safety_decision"):
        return "deterministic_safety"
    if result.get("fallback_applied"):
        return "safe_fallback"
    if result.get("actual_provider") == "system":
        return "deterministic"
    return "llm"


def _response_execution_metadata(
    result: dict[str, Any],
    response_origin: str,
    response_provider: str,
    response_model: str | None,
) -> dict[str, Any]:
    """Mô tả execution trung thực mà không gán system fallback cho generation model."""

    decision = result.get("agent_decision") or {}
    explicit_generation_invoked = result.get("generation_invoked")
    generation_invoked = (
        bool(explicit_generation_invoked)
        if explicit_generation_invoked is not None
        else bool(
            response_origin == "llm"
            and not result.get("fallback_applied")
            and response_provider != "system"
        )
    )
    if response_origin == "cache":
        response_status = "cached"
    elif response_origin == "deterministic_safety":
        response_status = "deterministic_safety"
    elif result.get("fallback_applied"):
        response_status = "generation_failed" if generation_invoked else "not_generated"
    else:
        response_status = "generated"

    generation_provider = result.get("generation_provider")
    generation_model = result.get("generation_model")
    if generation_invoked and not generation_provider and response_provider != "system":
        generation_provider = response_provider
        generation_model = response_model

    reason_code = result.get("fallback_reason_code")
    return {
        "response_status": response_status,
        "generation_invoked": generation_invoked,
        "fallback_reason_code": reason_code,
        "fallback_reason_label": fallback_reason_label(reason_code),
        "decision_provider": decision.get("provider"),
        "decision_model": decision.get("model"),
        "generation_provider": generation_provider,
        "generation_model": generation_model,
    }

def _used_retrieval(result: dict[str, Any], is_in_domain: Optional[bool]) -> bool:
    """Chỉ báo retrieval khi request thực sự đi vào runtime path đó."""

    if is_in_domain is not True or result.get("cache_hit"):
        return False
    if int(result.get("retrieval_attempt") or 0) > 0:
        return True
    status = result.get("retrieval_status")
    return status not in {None, "not_started", "skipped"}


def _cache_reason(result: dict[str, Any], is_in_domain: Optional[bool]) -> str | None:
    """Lý do cache cho metadata; giữ lý do đã ghi (kể cả khi không tra cache)."""

    if result.get("cache_checked") or result.get("cache_reason"):
        return result.get("cache_reason")
    return "out_of_domain" if not is_in_domain else "skipped"


def _log_error_type(message: str, exc: Exception, *args: Any) -> None:
    """Log operation context và exception class, không log raw exception text."""

    logger.error(message + " error_type=%s", *args, exc.__class__.__name__)



# --- DB Helper ---

async def _get_db_session():
    """Tạo async DB session; trả ``None`` khi database chưa available."""
    try:
        from src.database.connection import AsyncSessionLocal
        return AsyncSessionLocal()
    except Exception as e:
        logger.warning("Cannot create DB session: error_type=%s", e.__class__.__name__)
        return None


def _chat_db_timeout() -> float:
    """Optional SQL work has its own small budget outside the 210s Agent stage."""
    try:
        value = float(os.getenv("CHAT_DB_TIMEOUT_SECONDS", "2"))
    except ValueError:
        return 2.0
    return min(10.0, max(0.01, value)) if math.isfinite(value) else 2.0


async def _load_recent_history_from_db(session_id: str, owner_user_id: str) -> list[dict[str, str]]:
    """Nạp history gần nhất của phiên thuộc ``owner_user_id`` khi client không gửi history."""
    if MAX_CONVERSATION_HISTORY_MESSAGES <= 0:
        return []
    from src.database.repositories import chat_history as repo

    db_session = await _get_db_session()
    if db_session is None:
        return []

    try:
        async with asyncio.timeout(_chat_db_timeout()), db_session.begin():
            messages = await repo.get_recent_messages(
                session=db_session,
                session_id=session_id,
                owner_user_id=owner_user_id,
                limit=MAX_CONVERSATION_HISTORY_MESSAGES,
            )
        return [
            {
                "role": str(msg.get("role", ""))[:20],
                "content": repair_mojibake(str(msg.get("content", "")))[:MAX_HISTORY_MESSAGE_CHARS],
            }
            for msg in messages
            if msg.get("role") in {"user", "assistant"} and msg.get("content")
        ]
    except Exception as exc:
        logger.warning(
            "Could not load chat history from DB for session %s: error_type=%s",
            session_id,
            exc.__class__.__name__,
        )
        return []
    finally:
        await db_session.close()


def _request_payload_hash(request: ChatRequest) -> str:
    # Session is checked separately so a retry without a session can recover it.
    payload = request.model_dump(mode="json", exclude={"request_id", "session_id"})
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


async def _load_completed_request(request: ChatRequest, owner_user_id: str) -> ChatResponse | None:
    """Replay a persisted logical turn; never generate a different answer for its ID.

    Chỉ phát lại lượt chat thuộc chính tài khoản đang gọi; ``request_id`` đã được tài
    khoản khác dùng bị coi là xung đột mà không lộ nội dung.
    """
    if request.request_id is None:
        return None
    from src.database.repositories import chat_history as repo

    session = await _get_db_session()
    if session is None:
        return None
    try:
        async with asyncio.timeout(_chat_db_timeout()), session.begin():
            messages = await repo.get_request_messages(session, str(request.request_id))
    except Exception as exc:
        logger.warning("Request replay lookup unavailable: error_type=%s", exc.__class__.__name__)
        return None
    finally:
        await session.close()
    if not messages:
        return None
    if any(row.get("owner_user_id") != owner_user_id for row in messages):
        raise HTTPException(409, detail={"code": "request_id_conflict", "message": "Mã yêu cầu đã được sử dụng cho một lượt chat khác."})
    by_role = {row["role"]: row for row in messages}
    user = by_role.get("user") or {}
    assistant = by_role.get("assistant") or {}
    metadata = assistant.get("metadata") or {}
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except ValueError:
            metadata = {}
    if (
        not isinstance(metadata, dict)
        or metadata.get("request_payload_hash") != _request_payload_hash(request)
        or user.get("session_id") != assistant.get("session_id")
        or (request.session_id and request.session_id != assistant.get("session_id"))
        or user.get("content") != request.message
    ):
        raise HTTPException(409, detail={"code": "request_id_conflict", "message": "Mã yêu cầu đã được sử dụng cho một lượt chat khác."})
    sources = assistant.get("sources") or []
    if isinstance(sources, str):
        sources = json.loads(sources)
    return ChatResponse(
        answer=assistant["content"], session_id=assistant["session_id"], sources=sources,
        source_metadata=metadata.get("source_metadata") or [],
        metadata=ChatMetadata.model_validate({**metadata, "replayed": True}),
    )


def _acquire_chat_turn_lock(request: ChatRequest, principal: Principal) -> tuple[str, str, str]:
    """Chuẩn hóa đầu vào, kiểm tra giới hạn độ dài và khóa chống gửi trùng phiên/request.

    Khóa phiên gắn với chủ sở hữu nên người khác gửi cùng ``session_id`` không chặn được
    lượt chat của tài khoản này.
    """

    request_id = str(request.request_id or uuid.uuid4())
    request.message = repair_mojibake(request.message)
    request.conversation_history = _repair_history_messages(request.conversation_history)

    message_trimmed = request.message.strip() if request.message else ""
    if not message_trimmed:
        raise HTTPException(
            status_code=400,
            detail={"code": "empty_message", "message": "Câu hỏi không được để trống."},
        )

    if len(message_trimmed) > MAX_MESSAGE_CHARS:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "message_too_long",
                "message": (
                    f"Câu hỏi của bạn hơi dài. Vui lòng rút gọn dưới {MAX_MESSAGE_CHARS} ký tự "
                    "hoặc tách thành nhiều câu hỏi nhỏ."
                ),
            },
        )

    session_id = request.session_id or str(uuid.uuid4())[:12]
    lock_key = f"{principal.owner_key}:{session_id}"
    if lock_key in active_requests or request_id in active_request_ids:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "request_in_progress",
                "message": "Câu hỏi trước đang được xử lý. Vui lòng chờ hoàn tất rồi gửi câu tiếp theo.",
            },
        )

    active_requests.add(lock_key)
    active_request_ids.add(request_id)
    return request_id, session_id, lock_key


async def _authorize_chat_session(principal: Principal, session_id: Optional[str]) -> None:
    """Chặn tài khoản ghi/đọc tiếp vào phiên của người khác (trả 404, không lộ sự tồn tại).

    Lỗi DB không chặn lượt chat: mọi thao tác DB phía sau đều lọc theo chủ sở hữu.
    """
    if principal.kind != "user" or not session_id:
        return
    from src.database.repositories import chat_history as repo

    db_session = await _get_db_session()
    if db_session is None:
        return
    try:
        async with asyncio.timeout(_chat_db_timeout()), db_session.begin():
            exists, owner = await repo.get_session_owner(db_session, session_id)
    except Exception as exc:
        logger.warning("Session ownership check unavailable: error_type=%s", exc.__class__.__name__)
        return
    finally:
        await db_session.close()
    if exists and owner != principal.user_id:
        raise HTTPException(status_code=404, detail={"code": "session_not_found", "message": "Không tìm thấy đoạn chat."})


@router.post("/chat", response_model=ChatResponse, response_model_exclude_none=True)
async def chat_endpoint(
    request: ChatRequest,
    http_request: Request,
    principal: Principal = Depends(get_chat_principal),
):
    """
    Main chat endpoint to interact with the LangGraph Agent.
    After the agent responds, awaits persistence of the user message and
    assistant response to PostgreSQL. Persistence errors remain non-fatal.
    Khách bị giới hạn số câu ở server; chat của khách không lưu PostgreSQL.
    """
    ensure_model_allowed(principal, request.llm_provider)
    await _authorize_chat_session(principal, request.session_id)
    request_id, session_id, lock_key = _acquire_chat_turn_lock(request, principal)
    reservation = None
    try:
        reservation = await reserve_guest_question(principal, http_request)
        response = await _execute_locked_chat_turn(
            request,
            principal=principal,
            request_id=request_id,
            session_id=session_id,
            lock_key=lock_key,
        )
    except BaseException:
        await release_guest_question(reservation)
        active_request_ids.discard(request_id)
        active_requests.discard(lock_key)
        raise
    return response


@router.post("/chat/stream")
async def chat_stream_endpoint(
    request: ChatRequest,
    http_request: Request,
    background_tasks: BackgroundTasks,
    principal: Principal = Depends(get_chat_principal),
):
    """SSE endpoint phát trực tiếp tiến độ từng chặng và luồng văn bản sinh thời gian thực.

    Vẫn giữ nguyên 100% quy trình hậu kiểm ``answer_verifier``, lưu lịch sử PostgreSQL
    và exact cache Redis trước khi phát sự kiện ``complete`` cuối cùng.
    Lượt của khách được giữ chỗ trước khi stream và hoàn lại nếu không tạo được câu trả lời.
    """

    # Mốc đo thời gian tới chữ trả lời đầu tiên (TTFT) phía server, tính từ lúc nhận request.
    stream_started = time.perf_counter()
    ensure_model_allowed(principal, request.llm_provider)
    await _authorize_chat_session(principal, request.session_id)
    request_id, session_id, lock_key = _acquire_chat_turn_lock(request, principal)
    try:
        reservation = await reserve_guest_question(principal, http_request)
    except BaseException:
        active_request_ids.discard(request_id)
        active_requests.discard(lock_key)
        raise
    lock_released = False
    turn_completed = False

    async def _release_stream_locks() -> None:
        nonlocal lock_released
        if lock_released:
            return
        lock_released = True
        active_request_ids.discard(request_id)
        active_requests.discard(lock_key)
        if not turn_completed:
            await release_guest_question(reservation)

    # Đảm bảo nhả khóa an toàn ngay cả khi client ngắt kết nối trước khi ASGI bắt đầu duyệt generator.
    background_tasks.add_task(_release_stream_locks)

    def _sse_frame(event_name: str, data: dict[str, Any]) -> str:
        return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    async def _run_stream_worker(stream_queue: asyncio.Queue[dict[str, Any]]) -> ChatResponse:
        nonlocal turn_completed
        # Gắn và khôi phục ContextVar hoàn toàn bên trong coroutine thường (không vắt qua yield).
        stream_token = bind_chat_stream_queue(stream_queue)
        try:
            response = await _execute_locked_chat_turn(
                request,
                principal=principal,
                request_id=request_id,
                session_id=session_id,
                lock_key=lock_key,
                release_locks=False,
            )
            turn_completed = True
            return response
        finally:
            reset_chat_stream_scope(stream_token)

    first_answer_token_ms: float | None = None

    def _frame_for(msg: dict[str, Any]) -> str:
        # Ghi lại lúc gửi mảnh câu trả lời đầu tiên (event ``delta``) cho trình duyệt.
        # Chỉ đo, không đổi nội dung hay thứ tự sự kiện. Cache hit/luật an toàn không có delta.
        nonlocal first_answer_token_ms
        if msg["event"] == "delta" and first_answer_token_ms is None:
            first_answer_token_ms = (time.perf_counter() - stream_started) * 1000
        return _sse_frame(msg["event"], msg["data"])

    async def _event_stream():
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=1024)
        worker_task = asyncio.create_task(_run_stream_worker(queue))
        get_item_task: asyncio.Task[dict[str, Any]] | None = None
        try:
            while not worker_task.done():
                get_item_task = asyncio.create_task(queue.get())
                done, _pending = await asyncio.wait(
                    {get_item_task, worker_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if get_item_task in done:
                    msg = get_item_task.result()
                    get_item_task = None
                    yield _frame_for(msg)
                else:
                    get_item_task.cancel()
                    await asyncio.gather(get_item_task, return_exceptions=True)
                    get_item_task = None

            while not queue.empty():
                msg = queue.get_nowait()
                yield _frame_for(msg)

            final_response = await worker_task
            # Một dòng log cho mỗi lượt stream thành công: đủ để tính TTFT thật trên máy chạy
            # (``docker compose logs backend | grep "Chat stream timing"``).
            logger.info(
                "Chat stream timing request_id=%s first_answer_token_ms=%s total_ms=%.0f",
                request_id,
                f"{first_answer_token_ms:.0f}" if first_answer_token_ms is not None else "none",
                (time.perf_counter() - stream_started) * 1000,
            )
            yield _sse_frame(
                "complete",
                final_response.model_dump(mode="json", exclude_none=True),
            )
        except asyncio.CancelledError:
            if not worker_task.done():
                worker_task.cancel()
                await asyncio.gather(worker_task, return_exceptions=True)
            raise
        except HTTPException as http_exc:
            detail_obj = (
                http_exc.detail
                if isinstance(http_exc.detail, dict)
                else {"message": str(http_exc.detail)}
            )
            yield _sse_frame(
                "error",
                {"status": http_exc.status_code, "detail": detail_obj},
            )
        except Exception as exc:
            _log_error_type("Unhandled error in chat stream:", exc)
            yield _sse_frame(
                "error",
                {
                    "status": 500,
                    "detail": {"message": "Backend không thể xử lý yêu cầu. Vui lòng thử lại."},
                },
            )
        finally:
            if get_item_task is not None and not get_item_task.done():
                get_item_task.cancel()
                await asyncio.gather(get_item_task, return_exceptions=True)
            if not worker_task.done():
                worker_task.cancel()
                await asyncio.gather(worker_task, return_exceptions=True)
            await _release_stream_locks()

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        background=background_tasks,
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def _execute_locked_chat_turn(
    request: ChatRequest,
    *,
    principal: Principal,
    request_id: str,
    session_id: str,
    lock_key: str,
    release_locks: bool = True,
) -> ChatResponse:
    request_started = time.perf_counter()
    result: dict[str, Any] = {"request_id": request_id}
    langfuse_handle = None

    try:
        langfuse_handle = begin_langfuse_request(request_id)
        # Khách không có lịch sử trong PostgreSQL nên không phát lại hay nạp history từ DB.
        is_user = principal.kind == "user"
        replay = await _load_completed_request(request, principal.require_user_id()) if is_user else None
        if replay is not None:
            return replay
        history = []
        if MAX_CONVERSATION_HISTORY_MESSAGES > 0:
            if request.conversation_history:
                history = [
                    {"role": msg.role, "content": msg.content[:MAX_HISTORY_MESSAGE_CHARS]}
                    for msg in request.conversation_history[-MAX_CONVERSATION_HISTORY_MESSAGES:]
                ]
            elif request.session_id and is_user:
                history = await _load_recent_history_from_db(session_id, principal.require_user_id())
        logger.info(
            "Received chat request for session=%s, user_id_present=%s, message_chars=%d",
            session_id,
            bool(request.user_id),
            len(request.message),
        )
        result = await run_clinical_agent(
            message=request.message,
            request_id=request_id,
            user_id=request.user_id,
            session_id=session_id,
            conversation_history=history,
            llm_provider=request.llm_provider,
            llm_model=request.llm_model,
            allow_model_fallback=request.allow_model_fallback,
            bypass_cache=request.bypass_cache,
        )

        returned_request_id = result.get("request_id")
        if returned_request_id and returned_request_id != request_id:
            logger.warning(
                "Agent returned a non-canonical request identity; API identity retained."
            )
        result["request_id"] = request_id
        
        from src.agent.llm.provider import canonical_gemini_model

        model_name = canonical_gemini_model()
            
        is_in_domain = result.get("is_in_domain")
        used_retrieval = _used_retrieval(result, is_in_domain)
        
        answer_text = repair_mojibake(result.get("answer", ""))
        # Retrieved context remains diagnostic evidence, not an attribution for
        # a deterministic fallback that did not synthesize an answer from it.
        raw_sources_list = [] if result.get("fallback_applied") else result.get("sources", [])
        # Khi cache hit trả về nguồn web/hybrid mà vector_contexts rỗng, fallback sang
        # source_allowlist để giữ nguyên tiêu đề, cơ quan ban hành và đường dẫn nguồn.
        source_contexts = (
            []
            if result.get("fallback_applied")
            else (result.get("vector_contexts", []) or result.get("source_allowlist", []))
        )
        source_metadata = build_source_metadata(
            raw_sources_list,
            source_contexts,
        )
        sources_list = display_names_for_sources(raw_sources_list, source_contexts)
        answer_quality_report = result.get("answer_quality_report") or {}
        performance_timings = dict(result.get("performance_timings") or {})
        pipeline_fingerprint = result.get("pipeline_fingerprint")
        pipeline_manifest = result.get("pipeline_manifest") or {}
        debug_metadata_enabled = os.getenv("API_DEBUG_METADATA", "false").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        debug_metadata = None
        if debug_metadata_enabled:
            debug_metadata = {
                "pipeline_fingerprint": pipeline_fingerprint,
                "pipeline_phase": pipeline_manifest.get("phase") if isinstance(pipeline_manifest, dict) else None,
                "observability_exported": result.get("observability_exported"),
                "runtime_resilience": result.get("runtime_resilience"),
                "prompt_budget": result.get("prompt_budget"),
                "performance_timings": performance_timings,
                "evidence_assessment": result.get("evidence_assessment"),
                "answer_quality": {
                    "passed": answer_quality_report.get("passed") if isinstance(answer_quality_report, dict) else None,
                    "issue_count": len(answer_quality_report.get("issues", [])) if isinstance(answer_quality_report, dict) else 0,
                },
            }
        
        response_provider, response_model = _chat_metadata_identity(
            result,
            request,
            model_name,
        )
        response_origin = _response_origin(result, is_in_domain)
        execution_metadata = _response_execution_metadata(
            result,
            response_origin,
            response_provider,
            response_model,
        )

        # Build safe metadata dict for DB storage (no API keys, no raw exceptions)
        safe_db_metadata = {
            "request_id": request_id,
            "request_payload_hash": _request_payload_hash(request),
            "provider": response_provider,
            "model": response_model,
            "requested_provider": result.get("requested_provider") or request.llm_provider or "gemini",
            "requested_model": result.get("requested_model") or request.llm_model or model_name,
            "fallback_used": result.get("llm_fallback_used", False),
            "fallback_provider": result.get("fallback_provider"),
            "fallback_model": result.get("fallback_model"),
            "fallback_reason": result.get("fallback_reason"),
            "fallback_chain": result.get("fallback_chain"),
            "retrieval": (
                pipeline_manifest.get("retrieval_architecture", "dense_bm25_rrf")
                if used_retrieval and isinstance(pipeline_manifest, dict)
                else "skipped"
            ),
            "is_in_domain": is_in_domain,
            "response_origin": response_origin,
            **execution_metadata,
            "agent_decision": result.get("agent_decision"),
            "safety_decision": result.get("safety_decision"),
            "source_metadata": source_metadata,
            "used_retrieval": used_retrieval,
            "retrieval_status": result.get("retrieval_status"),
            "fallback_applied": bool(result.get("fallback_applied")),
            "fallback_type": result.get("fallback_type"),
            "fallback_cache_eligible": result.get("fallback_cache_eligible"),
            "pipeline_fingerprint": pipeline_fingerprint,
            "pipeline_manifest": {
                "phase": pipeline_manifest.get("phase") if isinstance(pipeline_manifest, dict) else None,
                "answer_cache_version": pipeline_manifest.get("answer_cache_version") if isinstance(pipeline_manifest, dict) else None,
                "retrieval_architecture": pipeline_manifest.get("retrieval_architecture") if isinstance(pipeline_manifest, dict) else None,
            },
            "answer_quality": {
                "checked": bool(answer_quality_report),
                "passed": answer_quality_report.get("passed") if isinstance(answer_quality_report, dict) else None,
                "issue_count": len(answer_quality_report.get("issues", [])) if isinstance(answer_quality_report, dict) else 0,
                "critical_count": (
                    sum(
                        1
                        for issue in answer_quality_report.get("issues", [])
                        if isinstance(issue, dict) and issue.get("severity") in {"error", "critical"}
                    )
                    if isinstance(answer_quality_report, dict)
                    else 0
                ),
            },
            "safe_fallback": {
                "retrieval_status": result.get("retrieval_status"),
                "fallback_applied": bool(result.get("fallback_applied")),
                "fallback_type": result.get("fallback_type"),
                "fallback_reason": result.get("fallback_reason"),
                "fallback_cache_eligible": result.get("fallback_cache_eligible"),
            },
            "evidence_assessment": result.get("evidence_assessment"),
            "cache": {
                "enabled": bool(result.get("cache_enabled", os.getenv("CACHE_ENABLED", "true").lower() == "true")),
                "checked": bool(result.get("cache_checked")),
                "hit": bool(result.get("cache_hit")),
                "reason": _cache_reason(result, is_in_domain),
                "answer_version": result.get("cache_metadata", {}).get("answer_version") if result.get("cache_hit") else CACHE_ANSWER_VERSION,
                "pipeline_fingerprint": result.get("cache_metadata", {}).get("pipeline_fingerprint") if result.get("cache_hit") else pipeline_fingerprint,
                "quality_checked": result.get("cache_metadata", {}).get("quality_checked") if result.get("cache_hit") else None,
                "quality_passed": result.get("cache_metadata", {}).get("quality_passed") if result.get("cache_hit") else None,
                "quality_reason": result.get("cache_metadata", {}).get("quality_reason") if result.get("cache_hit") else None
            },
            "runtime_resilience": result.get("runtime_resilience"),
            "safety_severity": result.get("safety_severity"),
        }
        
        # If cache hit, retrieve original model info
        cached_from_provider = None
        cached_from_model = None
        cached_at = None
        if result.get("cache_hit") and result.get("cache_metadata"):
            cached_from_provider = result["cache_metadata"].get("provider")
            cached_from_model = result["cache_metadata"].get("model")
            cached_at = result["cache_metadata"].get("created_at")
        
        # Persistence hoàn tất trước khi trả response, nhưng lỗi PostgreSQL là
        # non-fatal để không làm mất answer đã được Agent tạo thành công.
        persistence_error_type = None
        persistence_started = time.perf_counter()
        try:
            if is_user:
                logger.debug("Persisting chat exchange for session %s", session_id)
                # Persistence được await nhưng lỗi DB bị giữ ở nhánh best-effort,
                # nên response Agent vẫn trả được khi PostgreSQL tạm thời lỗi.
                await _persist_chat_to_db(
                    request_id=request_id,
                    session_id=session_id,
                    owner_user_id=principal.require_user_id(),
                    user_message=request.message,
                    assistant_answer=answer_text,
                    sources=sources_list,
                    db_metadata=safe_db_metadata,
                )
                logger.debug("Chat exchange persisted for session %s", session_id)
            else:
                # Chat khách chỉ được giữ tạm (TTL ngắn) để chuyển vào tài khoản khi đăng nhập.
                await guest_transcript.append_turn(
                    guest_hash=principal.require_guest_hash(),
                    session_id=session_id,
                    request_id=request_id,
                    user_message=request.message,
                    assistant_answer=answer_text,
                    sources=sources_list,
                    metadata=safe_db_metadata,
                )
        except Exception as db_err:
            persistence_error_type = db_err.__class__.__name__
            logger.warning(
                "Failed to persist chat to DB for session %s (non-fatal): error_type=%s",
                session_id,
                db_err.__class__.__name__,
            )
        finally:
            performance_timings["persistence"] = round(
                (time.perf_counter() - persistence_started) * 1000,
                3,
            )

        performance_timings["total_request"] = round(
            (time.perf_counter() - request_started) * 1000,
            3,
        )
        result["performance_timings"] = performance_timings
        result["persistence_error_type"] = persistence_error_type
        observability_exported = emit_request_completion(
            query=request.message,
            request_id=request_id,
            result=result,
            session_id=session_id,
            langfuse_handle=langfuse_handle,
        )
        result["observability_exported"] = observability_exported
        if debug_metadata is not None:
            debug_metadata["observability_exported"] = observability_exported
        
        return ChatResponse(
            answer=answer_text,
            session_id=session_id,
            sources=sources_list,
            source_metadata=source_metadata,
            metadata=ChatMetadata(
                request_id=request_id,
                provider=response_provider,
                model=response_model,
                requested_provider=result.get("requested_provider") or request.llm_provider or "gemini",
                requested_model=result.get("requested_model") or request.llm_model or model_name,
                fallback_used=result.get("llm_fallback_used", False),
                fallback_provider=result.get("fallback_provider"),
                fallback_model=result.get("fallback_model"),
                fallback_chain=result.get("fallback_chain"),
                retrieval=(
                    pipeline_manifest.get("retrieval_architecture", "dense_bm25_rrf")
                    if used_retrieval and isinstance(pipeline_manifest, dict)
                    else "skipped"
                ),
                is_in_domain=is_in_domain,
                used_retrieval=used_retrieval,
                fallback_reason=result.get("fallback_reason"),
                retrieval_status=result.get("retrieval_status"),
                fallback_applied=result.get("fallback_applied"),
                fallback_type=result.get("fallback_type"),
                fallback_reason_code=execution_metadata["fallback_reason_code"],
                fallback_reason_label=execution_metadata["fallback_reason_label"],
                fallback_cache_eligible=result.get("fallback_cache_eligible"),
                response_status=execution_metadata["response_status"],
                generation_invoked=execution_metadata["generation_invoked"],
                decision_provider=execution_metadata["decision_provider"],
                decision_model=execution_metadata["decision_model"],
                generation_provider=execution_metadata["generation_provider"],
                generation_model=execution_metadata["generation_model"],
                cache=ChatCacheMetadata(
                    enabled=bool(result.get("cache_enabled", os.getenv("CACHE_ENABLED", "true").lower() == "true")),
                    checked=bool(result.get("cache_checked")),
                    hit=bool(result.get("cache_hit")),
                    reason=_cache_reason(result, is_in_domain),
                    answer_version=result.get("cache_metadata", {}).get("answer_version") if result.get("cache_hit") else CACHE_ANSWER_VERSION,
                    pipeline_fingerprint=result.get("cache_metadata", {}).get("pipeline_fingerprint") if result.get("cache_hit") else pipeline_fingerprint,
                    quality_checked=result.get("cache_metadata", {}).get("quality_checked") if result.get("cache_hit") else None,
                    quality_passed=result.get("cache_metadata", {}).get("quality_passed") if result.get("cache_hit") else None,
                    quality_reason=result.get("cache_metadata", {}).get("quality_reason") if result.get("cache_hit") else None
                ),
                cached_from_provider=cached_from_provider,
                cached_from_model=cached_from_model,
                cached_at=cached_at,
                debug_metadata=debug_metadata,
                response_origin=response_origin,
                safety_severity=result.get("safety_severity"),
                safety_decision=result.get("safety_decision"),
                agent_decision=result.get("agent_decision"),
                history_saved=persistence_error_type is None,
            )
        )
        
    except asyncio.CancelledError:
        raise
    except HTTPException:
        raise
    except RuntimeResilienceError as e:
        result["performance_timings"] = {
            **(result.get("performance_timings") or {}),
            "total_request": round((time.perf_counter() - request_started) * 1000, 3),
        }
        emit_request_completion(
            query=request.message,
            request_id=request_id,
            result=result,
            session_id=session_id,
            error=e,
            error_stage="agent",
            langfuse_handle=langfuse_handle,
        )
        logger.warning(
            "Runtime resilience error processing chat request: error_type=%s",
            e.__class__.__name__,
        )
        detail = _safe_resilience_detail(e)
        detail["request_id"] = request_id
        raise HTTPException(status_code=_http_status_for_resilience_error(e), detail=detail)
    except Exception as e:
        result["performance_timings"] = {
            **(result.get("performance_timings") or {}),
            "total_request": round((time.perf_counter() - request_started) * 1000, 3),
        }
        emit_request_completion(
            query=request.message,
            request_id=request_id,
            result=result,
            session_id=session_id,
            error=e,
            error_stage="api",
            langfuse_handle=langfuse_handle,
        )
        _log_error_type("Error processing chat request:", e)
        # Return generic 500 error without leaking sensitive info
        raise HTTPException(status_code=500, detail="Internal server error processing the request.")
    finally:
        if langfuse_handle is not None:
            langfuse_handle.close()
        if release_locks:
            active_request_ids.discard(request_id)
            active_requests.discard(lock_key)


async def _persist_chat_to_db(
    request_id: str,
    session_id: str,
    owner_user_id: str,
    user_message: str,
    assistant_answer: str,
    sources: list,
    db_metadata: dict,
):
    """
    Lưu user message và assistant response vào PostgreSQL.

    Chat endpoint ``await`` hàm này; lỗi persistence được caller giữ ở nhánh
    non-fatal nên không thay thế answer đã tạo thành HTTP error.
    """
    from src.database.repositories import chat_history as repo
    
    db_session = await _get_db_session()
    if db_session is None:
        logger.warning("DB unavailable; skipping chat persistence for session %s.", session_id)
        return
    
    try:
        async with asyncio.timeout(_chat_db_timeout()), db_session.begin():
            # Create title from first 40 chars of user message
            title = user_message[:40] + ("..." if len(user_message) > 40 else "")
            
            # Upsert session; phiên đã thuộc tài khoản khác thì từ chối ghi.
            owned = await repo.create_or_update_session(
                session=db_session,
                session_id=session_id,
                title=title,
                owner_user_id=owner_user_id,
            )
            if not owned:
                raise PermissionError("chat session belongs to another account")
            
            # Hai tin cùng lượt lấy chung một mốc giờ, câu trả lời lệch 1 ms: đồng hồ có thể
            # trả cùng giá trị cho hai lần gọi liền nhau (độ phân giải thấp trên Windows), và
            # khi trùng giờ thì thứ tự theo id (uuid5) là ngẫu nhiên.
            turn_created_at = datetime.now(timezone.utc)
            await repo.save_message(
                session=db_session,
                session_id=session_id,
                role="user",
                content=user_message,
                message_id=str(uuid.uuid5(uuid.UUID(request_id), "user")),
                created_at=turn_created_at,
            )
            
            # Save assistant message
            await repo.save_message(
                session=db_session,
                session_id=session_id,
                role="assistant",
                content=assistant_answer,
                message_id=str(uuid.uuid5(uuid.UUID(request_id), "assistant")),
                sources=sources,
                metadata=db_metadata,
                created_at=turn_created_at + timedelta(milliseconds=1),
            )
            
            # Touch session updated_at
            await repo.touch_session(session=db_session, session_id=session_id)
        
        logger.debug("Chat persisted to DB for session %s", session_id)
    except Exception as e:
        logger.warning(
            "DB persistence error for session %s: error_type=%s",
            session_id,
            e.__class__.__name__,
        )
        raise
    finally:
        await db_session.close()
