"""FastAPI boundary cho Agent, health/model endpoints và chat persistence.

API validate request, gọi ``run_clinical_agent``, map lỗi resilience sang HTTP và
đóng gói metadata/source cho frontend. Retrieval/generation/safety thuộc các
module owner phía dưới; file này không tự chấm evidence hay sinh answer.
"""

import asyncio
import hashlib
import json
import logging
import math
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# Nạp .env trước khi khởi tạo config/module phụ thuộc environment.
load_dotenv()

# API process sở hữu cấu hình logging cơ bản; payload/secret không được log.
_LOG_LEVEL_NAME = os.getenv("LOG_LEVEL", "INFO").strip().upper()
logging.basicConfig(
    level=getattr(logging, _LOG_LEVEL_NAME, logging.INFO),
    format="%(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

from src.agent.graph import run_clinical_agent
from src.agent.source_presentation import build_source_metadata, display_names_for_sources
from src.agent.stream_events import bind_chat_stream_queue, reset_chat_stream_scope
from src.agent.text_encoding import repair_mojibake
from src.observability.langfuse_sink import (
    begin_langfuse_request,
    langfuse_backend_status,
    shutdown_langfuse,
)
from src.observability.trace_exporter import emit_request_completion
from src.observability.versioning import get_answer_cache_version
from src.quality.safe_fallback import fallback_reason_label
from src.retrieval.reranker import shutdown_reranker_executor
from src.retrieval.service import warm_process_reranker
from src.resilience.exceptions import (
    AgentTimeoutError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RetryExhaustedError,
    RuntimeResilienceError,
    StageTimeoutError,
)

# Đây là input/resource limits, không phải ngưỡng confidence y khoa.
MAX_MESSAGE_CHARS = int(os.getenv("MAX_MESSAGE_CHARS", 500))
MAX_CONVERSATION_HISTORY_MESSAGES = int(os.getenv("MAX_CONVERSATION_HISTORY_MESSAGES", 10))
MAX_HISTORY_MESSAGE_CHARS = int(os.getenv("MAX_HISTORY_MESSAGE_CHARS", 1000))
CACHE_ANSWER_VERSION = get_answer_cache_version()

DEFAULT_CORS_ORIGINS = (
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)


def parse_cors_origins(raw_value: str | None = None) -> list[str]:
    """Parse CORS origins tường minh mà không fallback sang wildcard thiếu an toàn."""

    raw = raw_value if raw_value is not None else os.getenv("CORS_ALLOW_ORIGINS", "")
    candidates = raw.split(",") if raw.strip() else list(DEFAULT_CORS_ORIGINS)
    origins: list[str] = []
    seen: set[str] = set()
    for origin in candidates:
        normalized = origin.strip().rstrip("/")
        if not normalized or normalized in seen:
            continue
        if normalized == "*":
            logger.warning("Ignoring wildcard CORS origin because credentials are enabled.")
            continue
        origins.append(normalized)
        seen.add(normalized)
    return origins or list(DEFAULT_CORS_ORIGINS)
RELEASE_READINESS_TEST_MODES = {"http_double", "deterministic"}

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


def _release_readiness_test_mode_enabled() -> bool:
    return os.getenv("RELEASE_READINESS_TEST_MODE", "").strip().lower() in RELEASE_READINESS_TEST_MODES


def _env_enabled(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


async def _run_release_readiness_agent_override(
    request: "ChatRequest",
    session_id: str,
    request_id: str,
) -> dict[str, Any]:
    """HTTP-boundary test double deterministic chỉ dành cho readiness check."""

    if not _release_readiness_test_mode_enabled():
        raise RuntimeError("Release readiness test mode is not enabled.")

    message = request.message.strip()
    pipeline_manifest = {
        "phase": "production",
        "answer_cache_version": CACHE_ANSWER_VERSION,
        "end_to_end_release_readiness_version": os.getenv(
            "END_TO_END_RELEASE_READINESS_VERSION",
            "end_to_end_release_readiness_v1",
        ),
    }

    if message == "__release_readiness_503__":
        raise ProviderUnavailableError("release readiness provider unavailable")
    if message == "__release_readiness_504__":
        raise AgentTimeoutError("release readiness timeout")

    fallback_applied = message == "__release_readiness_safe_fallback__"
    llm_fallback_used = message == "__release_readiness_fallback__"
    answer = (
        "Không có đủ bằng chứng đáng tin cậy trong kho tri thức để trả lời chắc chắn. "
        "Bạn nên hỏi bác sĩ da liễu nếu triệu chứng nặng lên."
        if fallback_applied
        else "Phản hồi kiểm tra hợp đồng HTTP bằng tiếng Việt."
    )

    return {
        "request_id": request_id,
        "answer": answer,
        "session_id": session_id,
        "sources": [] if fallback_applied else ["release_readiness_fixture"],
        "retrieval_status": "no_evidence" if fallback_applied else "release_readiness_double",
        "fallback_applied": fallback_applied,
        "fallback_type": "no_retrieval_evidence" if fallback_applied else "none",
        "fallback_reason": "release readiness no evidence" if fallback_applied else None,
        "fallback_cache_eligible": False if fallback_applied else True,
        "is_in_domain": True,
        "cache_checked": True,
        "cache_hit": False,
        "cache_reason": "safe_fallback_no_retrieval_evidence" if fallback_applied else "bypassed",
        "cache_metadata": {},
        "actual_provider": "ollama" if llm_fallback_used else ("system" if fallback_applied else "gemini"),
        "actual_model": os.getenv("OLLAMA_MODEL", "qwen3:8b") if llm_fallback_used else (None if fallback_applied else os.getenv("GOOGLE_MODEL", "gemini-3.5-flash-lite")),
        "llm_fallback_used": llm_fallback_used,
        "fallback_provider": "ollama" if llm_fallback_used else None,
        "fallback_model": os.getenv("OLLAMA_MODEL", "qwen3:8b") if llm_fallback_used else None,
        "pipeline_fingerprint": "release_readiness_test_fingerprint",
        "pipeline_manifest": pipeline_manifest,
        "answer_quality_report": {"passed": True, "issues": []},
    }


def _repair_history_messages(messages: list["ChatHistoryMessage"]) -> list["ChatHistoryMessage"]:
    for msg in messages:
        msg.content = repair_mojibake(msg.content)
    return messages

# Initialize FastAPI app
app = FastAPI(
    title="Acne Advisor AI API",
    description=(
        "REST API for Acne Advisor AI, a Vietnamese evidence-grounded acne "
        "information and advisory assistant using bounded Agentic RAG"
    ),
    version="0.1.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=parse_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
async def shutdown_runtime_connections():
    from src.cache.redis_cache import close_redis
    from src.database.connection import engine
    from src.database.vector_store import QdrantVectorStore

    try:
        await close_redis()
    finally:
        try:
            await QdrantVectorStore.close_shared_client()
        finally:
            await engine.dispose()


from src.retrieval.graph_retriever import Neo4jGraphStore

app.router.add_event_handler("shutdown", shutdown_langfuse)
app.router.add_event_handler("shutdown", shutdown_reranker_executor)
app.router.add_event_handler("shutdown", Neo4jGraphStore.close_shared_driver)
app.router.add_event_handler("shutdown", shutdown_runtime_connections)
app.router.add_event_handler("startup", warm_process_reranker)


# --- Pydantic Models ---

class HealthResponse(BaseModel):
    status: str
    service: str
    postgres: Optional[str] = None
    qdrant: Optional[str] = None
    neo4j: Optional[str] = None
    redis: Optional[str] = None
    ollama: Optional[str] = None
    cache_enabled: Optional[bool] = None
    checks: Optional[dict[str, Any]] = None

class ChatHistoryMessage(BaseModel):
    # Chỉ nhận hai vai trò hội thoại thật. Role được chèn nguyên văn vào prompt và safety
    # chỉ xét lượt "user", nên một role tùy ý (ví dụ "system") không được lọt vào.
    role: Literal["user", "assistant"]
    content: str

class ChatRequest(BaseModel):
    message: str
    request_id: Optional[uuid.UUID] = None
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    conversation_history: list[ChatHistoryMessage] = Field(default_factory=list)
    llm_provider: Literal["gemini", "ollama", "local"] | None = None
    llm_model: Optional[str] = None
    allow_model_fallback: bool = False
    bypass_cache: bool = False

class ChatCacheMetadata(BaseModel):
    enabled: bool
    checked: bool
    hit: bool
    reason: Optional[str] = None
    answer_version: Optional[str] = None
    quality_checked: Optional[bool] = None
    quality_passed: Optional[bool] = None
    quality_reason: Optional[str] = None
    pipeline_fingerprint: Optional[str] = None

class ChatMetadata(BaseModel):
    request_id: str
    replayed: bool = False
    provider: str
    model: Optional[str] = None
    requested_provider: Optional[str] = None
    requested_model: Optional[str] = None
    fallback_used: bool
    fallback_provider: Optional[str] = None
    fallback_model: Optional[str] = None
    fallback_chain: Optional[list[dict[str, Any]]] = None
    retrieval: str
    is_in_domain: Optional[bool] = None
    used_retrieval: Optional[bool] = None
    fallback_reason: Optional[str] = None
    retrieval_status: Optional[str] = None
    fallback_applied: Optional[bool] = None
    fallback_type: Optional[str] = None
    fallback_reason_code: Optional[str] = None
    fallback_reason_label: Optional[str] = None
    fallback_cache_eligible: Optional[bool] = None
    response_status: Optional[str] = None
    generation_invoked: Optional[bool] = None
    decision_provider: Optional[str] = None
    decision_model: Optional[str] = None
    generation_provider: Optional[str] = None
    generation_model: Optional[str] = None
    cache: Optional[ChatCacheMetadata] = None
    cached_from_provider: Optional[str] = None
    cached_from_model: Optional[str] = None
    cached_at: Optional[str] = None
    debug_metadata: Optional[dict[str, Any]] = None
    response_origin: Optional[str] = None
    safety_severity: Optional[str] = None
    safety_decision: Optional[dict[str, Any]] = None
    agent_decision: Optional[dict[str, Any]] = None

class ChatResponse(BaseModel):
    answer: str
    session_id: Optional[str] = None
    sources: list[str] = Field(default_factory=list)
    source_metadata: list[dict[str, Any]] = Field(default_factory=list)
    metadata: ChatMetadata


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


def _log_error_type(message: str, exc: Exception, *args: Any) -> None:
    """Log operation context và exception class, không log raw exception text."""

    logger.error(message + " error_type=%s", *args, exc.__class__.__name__)


class RetrieveResponse(BaseModel):
    query: str
    vector_contexts: list[dict[str, Any]] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelEntry(BaseModel):
    provider: str
    model: str
    model_id: str
    label: str
    display_name: str
    type: str
    available: bool
    is_default: bool = False


class ModelsResponse(BaseModel):
    default_provider: str
    default_model: str
    default_model_id: str
    models: list[ModelEntry] = Field(default_factory=list)


# --- Chat History Models ---

class SessionResponse(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    hidden: bool = False

class MessageResponse(BaseModel):
    id: Optional[str] = None
    role: str
    content: str
    sources: Optional[list] = None
    metadata: Optional[dict] = None
    created_at: Optional[str] = None

class RenameRequest(BaseModel):
    title: str


class RenameResponse(BaseModel):
    status: str
    session_id: str
    title: str


class HideResponse(BaseModel):
    status: str
    session_id: str
    hidden: bool

class SyncMessagePayload(BaseModel):
    id: Optional[str] = None
    role: str
    content: str
    sources: Optional[list] = None
    metadata: Optional[dict] = None
    created_at: Optional[float] = None  # JS timestamp (milliseconds)

class SyncSessionPayload(BaseModel):
    id: str
    title: str
    created_at: Optional[float] = None  # JS timestamp
    updated_at: Optional[float] = None
    hidden: bool = False
    messages: list[SyncMessagePayload] = Field(default_factory=list)

class SyncRequest(BaseModel):
    sessions: list[SyncSessionPayload]

class SyncResponse(BaseModel):
    synced: int
    skipped: int
    errors: int

class ClearChatHistoryResponse(BaseModel):
    ok: bool
    deleted_sessions: int
    deleted_messages: int
    deleted_redis_keys: int
    redis_key_patterns: list[str] = Field(default_factory=list)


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


async def _load_recent_history_from_db(session_id: str) -> list[dict[str, str]]:
    """Nạp history gần nhất khi client không gửi history của session."""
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


async def _load_completed_request(request: ChatRequest) -> ChatResponse | None:
    """Replay a persisted logical turn; never generate a different answer for its ID."""
    if request.request_id is None or _release_readiness_test_mode_enabled():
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


async def _delete_app_redis_cache_keys() -> tuple[int, list[str]]:
    """Delete only Acne Advisor AI answer-cache keys; never FLUSHALL."""
    from src.cache.redis_cache import get_redis

    patterns = ["cache:answer:*"]
    deleted = 0
    try:
        redis = await get_redis()
        if redis is None:
            return 0, patterns

        # Xóa cache Redis theo chế độ fail-open vì PostgreSQL đã commit thành công;
        # nếu Redis lỗi tạm thời cũng không làm mất trạng thái hoặc trả 500 sai lệch.
        for pattern in patterns:
            cursor = 0
            while True:
                cursor, keys = await redis.scan(
                    cursor=cursor,
                    match=pattern,
                    count=500,
                )
                if keys:
                    deleted += int(await redis.delete(*keys))
                if cursor == 0:
                    break
    except Exception as exc:
        logger.warning(
            "Redis cache cleanup failed open: error_type=%s",
            exc.__class__.__name__,
        )
    return deleted, patterns


# --- Endpoints ---

@app.get("/live")
async def liveness():
    """Process liveness, with no dependency probes or provider calls."""
    return {"status": "ok", "service": "acne-advisor-api"}


@app.get("/ready", response_model=HealthResponse)
async def readiness(response: Response):
    """Core dependency/config readiness; external paid providers are not probed."""
    health = await health_check()
    if health.status != "ok":
        response.status_code = 503
    return health

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    if _release_readiness_test_mode_enabled() and os.getenv("RELEASE_READINESS_HEALTH_DOUBLE", "false").lower() == "true":
        checks = {
            "postgres": {"status": "ok"},
            "qdrant": {"status": "ok"},
            "neo4j": {"status": "ok"},
            "redis": {"status": "ok"},
            "ollama": {"status": "ok"},
            "langfuse": langfuse_backend_status(),
        }
        return HealthResponse(
            status="ok",
            service="acne-advisor-api",
            postgres="ok",
            qdrant="ok",
            neo4j="ok",
            redis="ok",
            ollama="ok",
            cache_enabled=os.getenv("CACHE_ENABLED", "true").lower() == "true",
            checks=checks,
        )

    from src.api.preflight import run_runtime_preflight

    preflight = await run_runtime_preflight()
    checks = {**preflight["checks"], "langfuse": langfuse_backend_status()}
    cache_enabled = os.getenv("CACHE_ENABLED", "true").lower() == "true"
    
    return HealthResponse(
        status=preflight["status"],
        service="acne-advisor-api",
        postgres=checks["postgres"]["status"],
        qdrant=checks["qdrant"]["status"],
        neo4j=checks["neo4j"]["status"],
        redis=checks["redis"]["status"],
        ollama=checks["ollama"]["status"],
        cache_enabled=cache_enabled,
        checks=checks,
    )


@app.get("/retrieve", response_model=RetrieveResponse)
async def retrieve_endpoint(q: str, top_k: int = 5):
    """Debug endpoint for the canonical Dense + BM25 + Graph, RRF and rerank retrieval path."""
    if not _env_enabled("ENABLE_DIAGNOSTIC_RETRIEVE"):
        raise HTTPException(status_code=404, detail="Not found.")
    query = q.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    top_k = max(1, min(top_k, 20))

    from src.retrieval.service import EvidenceRetriever

    retriever = EvidenceRetriever()
    try:
        result = await retriever.retrieve(query=query, top_k=top_k)
        return RetrieveResponse(
            query=query,
            vector_contexts=result.vector_contexts,
            sources=result.sources,
            metadata=result.metadata,
        )
    except Exception as exc:
        _log_error_type("Retrieval endpoint failed:", exc)
        raise HTTPException(status_code=500, detail="Retrieval failed.")
    finally:
        await retriever.close()

@app.get("/models", response_model=ModelsResponse)
async def list_models():
    """List available LLM models."""
    from src.agent.llm.ollama_client import list_ollama_models
    from src.agent.llm.provider import DEFAULT_GEMINI_MODEL, parse_google_fallback_models
    
    ollama_models = await list_ollama_models()
    gemini_model = os.getenv("GOOGLE_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    if gemini_model == "gemini-1.5-flash":
        gemini_model = DEFAULT_GEMINI_MODEL
    gemini_fallback_models = parse_google_fallback_models(primary_model=gemini_model)
    configured_ollama_model = os.getenv("OLLAMA_MODEL", "qwen3:8b").strip() or "qwen3:8b"
    short_ollama_names = {str(m).split(":")[0] for m in ollama_models if m}
    ollama_available = (
        configured_ollama_model in ollama_models
        or configured_ollama_model in short_ollama_names
    )

    def model_entry(
        *,
        provider: str,
        model_id: str,
        display_name: str,
        model_type: str,
        available: bool,
        is_default: bool = False,
    ) -> dict[str, Any]:
        return {
            "provider": provider,
            "model": model_id,
            "model_id": model_id,
            "label": display_name,
            "display_name": display_name,
            "type": model_type,
            "available": available,
            "is_default": is_default,
        }
    
    models = [
        model_entry(
            provider="gemini",
            model_id=gemini_model,
            display_name=_display_name_for_model(gemini_model),
            model_type="cloud",
            available=True,
            is_default=True,
        ),
    ]
    models.extend(
        model_entry(
            provider="gemini",
            model_id=fallback_model,
            display_name=_display_name_for_model(fallback_model),
            model_type="cloud",
            available=True,
            is_default=False,
        )
        for fallback_model in gemini_fallback_models
    )
    models.append(
        model_entry(
            provider="ollama",
            model_id=configured_ollama_model,
            display_name=(
                "Qwen3 8B Local"
                if configured_ollama_model == "qwen3:8b"
                else f"{configured_ollama_model} (Local)"
            ),
            model_type="local",
            available=ollama_available,
        )
    )

    seen_model_keys: set[tuple[str, str]] = set()
    deduped_models: list[dict[str, Any]] = []
    for item in models:
        key = (item["provider"], item["model_id"])
        if key in seen_model_keys:
            continue
        seen_model_keys.add(key)
        deduped_models.append(item)

    return {
        "default_provider": "gemini",
        "default_model": gemini_model,
        "default_model_id": gemini_model,
        "models": deduped_models,
    }


def _display_name_for_model(model_id: str) -> str:
    aliases = {
        "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite",
        "gemini-3.5-flash": "Gemini 3.5 Flash",
        "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
        "gemini-2.5-flash": "Gemini 2.5 Flash",
    }
    return aliases.get(model_id, model_id)

def _acquire_chat_turn_lock(request: ChatRequest) -> tuple[str, str]:
    """Chuẩn hóa đầu vào, kiểm tra giới hạn độ dài và khóa chống gửi trùng phiên/request."""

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
    if session_id in active_requests or request_id in active_request_ids:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "request_in_progress",
                "message": "Câu hỏi trước đang được xử lý. Vui lòng chờ hoàn tất rồi gửi câu tiếp theo.",
            },
        )

    active_requests.add(session_id)
    active_request_ids.add(request_id)
    return request_id, session_id


@app.post("/chat", response_model=ChatResponse, response_model_exclude_none=True)
async def chat_endpoint(request: ChatRequest):
    """
    Main chat endpoint to interact with the LangGraph Agent.
    After the agent responds, awaits persistence of the user message and
    assistant response to PostgreSQL. Persistence errors remain non-fatal.
    """
    request_id, session_id = _acquire_chat_turn_lock(request)
    return await _execute_locked_chat_turn(
        request,
        request_id=request_id,
        session_id=session_id,
    )


@app.post("/chat/stream")
async def chat_stream_endpoint(request: ChatRequest, background_tasks: BackgroundTasks):
    """SSE endpoint phát trực tiếp tiến độ từng chặng và luồng văn bản sinh thời gian thực.

    Vẫn giữ nguyên 100% quy trình hậu kiểm ``answer_verifier``, lưu lịch sử PostgreSQL
    và exact cache Redis trước khi phát sự kiện ``complete`` cuối cùng.
    """

    request_id, session_id = _acquire_chat_turn_lock(request)
    lock_released = False

    def _release_stream_locks() -> None:
        nonlocal lock_released
        if lock_released:
            return
        lock_released = True
        active_request_ids.discard(request_id)
        active_requests.discard(session_id)

    # Đảm bảo nhả khóa an toàn ngay cả khi client ngắt kết nối trước khi ASGI bắt đầu duyệt generator.
    background_tasks.add_task(_release_stream_locks)

    def _sse_frame(event_name: str, data: dict[str, Any]) -> str:
        return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    async def _run_stream_worker(stream_queue: asyncio.Queue[dict[str, Any]]) -> ChatResponse:
        # Gắn và khôi phục ContextVar hoàn toàn bên trong coroutine thường (không vắt qua yield).
        stream_token = bind_chat_stream_queue(stream_queue)
        try:
            return await _execute_locked_chat_turn(
                request,
                request_id=request_id,
                session_id=session_id,
                release_locks=False,
            )
        finally:
            reset_chat_stream_scope(stream_token)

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
                    yield _sse_frame(msg["event"], msg["data"])
                else:
                    get_item_task.cancel()
                    await asyncio.gather(get_item_task, return_exceptions=True)
                    get_item_task = None

            while not queue.empty():
                msg = queue.get_nowait()
                yield _sse_frame(msg["event"], msg["data"])

            final_response = await worker_task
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
            _release_stream_locks()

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
    request_id: str,
    session_id: str,
    release_locks: bool = True,
) -> ChatResponse:
    request_started = time.perf_counter()
    result: dict[str, Any] = {"request_id": request_id}
    langfuse_handle = None

    try:
        langfuse_handle = begin_langfuse_request(request_id)
        replay = await _load_completed_request(request)
        if replay is not None:
            return replay
        history = []
        if MAX_CONVERSATION_HISTORY_MESSAGES > 0:
            if request.conversation_history:
                history = [
                    {"role": msg.role, "content": msg.content[:MAX_HISTORY_MESSAGE_CHARS]}
                    for msg in request.conversation_history[-MAX_CONVERSATION_HISTORY_MESSAGES:]
                ]
            elif request.session_id:
                history = await _load_recent_history_from_db(session_id)
        logger.info(
            "Received chat request for session=%s, user_id_present=%s, message_chars=%d",
            session_id,
            bool(request.user_id),
            len(request.message),
        )
        if _release_readiness_test_mode_enabled():
            result = await _run_release_readiness_agent_override(request, session_id, request_id)
        else:
            result = await run_clinical_agent(
                message=request.message,
                request_id=request_id,
                user_id=request.user_id,
                session_id=session_id,
                conversation_history=history,
                llm_provider=request.llm_provider,
                llm_model=request.llm_model,
                allow_model_fallback=request.allow_model_fallback,
                bypass_cache=request.bypass_cache
            )

        returned_request_id = result.get("request_id")
        if returned_request_id and returned_request_id != request_id:
            logger.warning(
                "Agent returned a non-canonical request identity; API identity retained."
            )
        result["request_id"] = request_id
        
        model_name = os.getenv("GOOGLE_MODEL", "gemini-3.5-flash-lite")
        if model_name == "gemini-1.5-flash":
            model_name = "gemini-3.5-flash-lite"
            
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
                "reason": result.get("cache_reason") if result.get("cache_checked") or result.get("cache_reason") == "bypassed" else ("out_of_domain" if not is_in_domain else "skipped"),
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
        persistence_skipped = _release_readiness_test_mode_enabled()
        if persistence_skipped:
            logger.info("Skipping DB persistence in release-readiness test mode.")
            performance_timings["persistence"] = 0.0
        else:
            persistence_started = time.perf_counter()
            try:
                logger.debug("Persisting chat exchange for session %s", session_id)
                # Persistence được await nhưng lỗi DB bị giữ ở nhánh best-effort,
                # nên response Agent vẫn trả được khi PostgreSQL tạm thời lỗi.
                await _persist_chat_to_db(
                    request_id=request_id,
                    session_id=session_id,
                    user_id=request.user_id,
                    user_message=request.message,
                    assistant_answer=answer_text,
                    sources=sources_list,
                    db_metadata=safe_db_metadata,
                )
                logger.debug("Chat exchange persisted for session %s", session_id)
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
        result["persistence_skipped"] = persistence_skipped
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
                    reason=result.get("cache_reason") if result.get("cache_checked") or result.get("cache_reason") == "bypassed" else ("out_of_domain" if not is_in_domain else "skipped"),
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
            active_requests.discard(session_id)


async def _persist_chat_to_db(
    request_id: str,
    session_id: str,
    user_id: Optional[str],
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
            
            # Upsert session
            await repo.create_or_update_session(
                session=db_session,
                session_id=session_id,
                title=title,
                user_id=user_id,
            )
            
            # Save user message
            await repo.save_message(
                session=db_session,
                session_id=session_id,
                role="user",
                content=user_message,
                message_id=str(uuid.uuid5(uuid.UUID(request_id), "user")),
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


# --- Chat History Endpoints ---

@app.get("/chat/sessions", response_model=list[SessionResponse])
async def get_chat_sessions(
    user_id: Optional[str] = None,
    include_hidden: bool = False,
):
    """Get all chat sessions, sorted by updated_at DESC."""
    from src.database.repositories import chat_history as repo
    
    db_session = await _get_db_session()
    if db_session is None:
        raise HTTPException(status_code=503, detail="Database unavailable.")
    
    try:
        async with db_session.begin():
            sessions = await repo.get_sessions(
                session=db_session,
                user_id=user_id,
                include_hidden=include_hidden,
            )
        
        return [
            SessionResponse(
                id=s["id"],
                title=s["title"],
                created_at=s["created_at"].isoformat() if s.get("created_at") else "",
                updated_at=s["updated_at"].isoformat() if s.get("updated_at") else "",
                hidden=s.get("hidden", False),
            )
            for s in sessions
        ]
    except Exception as e:
        _log_error_type("Error fetching sessions:", e)
        raise HTTPException(status_code=500, detail="Failed to fetch chat sessions.")
    finally:
        await db_session.close()


@app.delete("/chat/sessions", response_model=ClearChatHistoryResponse)
async def delete_all_chat_sessions():
    """
    Delete all persisted chat history and app-owned Redis answer cache.

    Safety:
    - Deletes chat_messages and chat_sessions rows only.
    - Does not drop tables.
    - Does not touch Qdrant, Neo4j, ingestion data, or indexed knowledge stores.
    - Deletes Redis keys only under the app answer-cache prefix.
    """
    if active_requests:
        raise HTTPException(409, detail={"code": "request_in_progress", "message": "Vui lòng chờ lượt chat đang xử lý hoàn tất trước khi xóa lịch sử."})
    from src.database.repositories import chat_history as repo

    db_session = await _get_db_session()
    if db_session is None:
        raise HTTPException(status_code=503, detail="Database unavailable.")

    try:
        async with db_session.begin():
            counts = await repo.delete_all_chat_history(session=db_session)

        deleted_redis_keys, patterns = await _delete_app_redis_cache_keys()

        return ClearChatHistoryResponse(
            ok=True,
            deleted_sessions=counts["deleted_sessions"],
            deleted_messages=counts["deleted_messages"],
            deleted_redis_keys=deleted_redis_keys,
            redis_key_patterns=patterns,
        )
    except Exception as exc:
        _log_error_type("Failed to delete chat history:", exc)
        raise HTTPException(status_code=500, detail="Failed to delete chat history.")
    finally:
        await db_session.close()


@app.get("/chat/sessions/{session_id}/messages", response_model=list[MessageResponse])
async def get_chat_messages(
    session_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    """Get messages for a specific chat session."""
    from src.database.repositories import chat_history as repo
    
    db_session = await _get_db_session()
    if db_session is None:
        raise HTTPException(status_code=503, detail="Database unavailable.")
    
    try:
        async with db_session.begin():
            messages = await repo.get_messages(
                session=db_session,
                session_id=session_id,
                limit=limit,
                offset=offset,
            )
        
        return [
            MessageResponse(
                id=m.get("id"),
                role=m["role"],
                content=m["content"],
                sources=m.get("sources"),
                metadata=m.get("metadata"),
                created_at=m["created_at"].isoformat() if m.get("created_at") else None,
            )
            for m in messages
        ]
    except Exception as e:
        _log_error_type("Error fetching messages:", e)
        raise HTTPException(status_code=500, detail="Failed to fetch messages.")
    finally:
        await db_session.close()


@app.patch("/chat/sessions/{session_id}/rename", response_model=RenameResponse)
async def rename_chat_session(session_id: str, body: RenameRequest):
    """Rename a chat session."""
    from src.database.repositories import chat_history as repo
    
    body.title = repair_mojibake(body.title)

    if not body.title or not body.title.strip():
        raise HTTPException(status_code=400, detail="Title cannot be empty.")
    
    db_session = await _get_db_session()
    if db_session is None:
        raise HTTPException(status_code=503, detail="Database unavailable.")
    
    try:
        async with db_session.begin():
            updated = await repo.rename_session(
                session=db_session,
                session_id=session_id,
                title=body.title.strip(),
            )
        
        if not updated:
            raise HTTPException(status_code=404, detail="Session not found.")
        
        return {"status": "ok", "session_id": session_id, "title": body.title.strip()}
    except HTTPException:
        raise
    except Exception as e:
        _log_error_type("Error renaming session:", e)
        raise HTTPException(status_code=500, detail="Failed to rename session.")
    finally:
        await db_session.close()


@app.patch("/chat/sessions/{session_id}/hide", response_model=HideResponse)
async def hide_chat_session(session_id: str):
    """
    Hide a chat session by setting hidden=true.
    Does NOT delete any data from the database.
    """
    from src.database.repositories import chat_history as repo
    
    db_session = await _get_db_session()
    if db_session is None:
        raise HTTPException(status_code=503, detail="Database unavailable.")
    
    try:
        async with db_session.begin():
            updated = await repo.hide_session(
                session=db_session,
                session_id=session_id,
            )
        
        if not updated:
            raise HTTPException(status_code=404, detail="Session not found.")
        
        return {"status": "ok", "session_id": session_id, "hidden": True}
    except HTTPException:
        raise
    except Exception as e:
        _log_error_type("Error hiding session:", e)
        raise HTTPException(status_code=500, detail="Failed to hide session.")
    finally:
        await db_session.close()


@app.post("/chat/sessions/sync", response_model=SyncResponse)
async def sync_sessions(body: SyncRequest):
    """
    Bulk import sessions + messages from localStorage to PostgreSQL.
    
    Safety:
    - Only imports sessions that don't already exist in DB.
    - For sessions that already exist, merges NEW messages (dedup by message ID).
    - Does NOT overwrite newer DB data with older localStorage data.
    - Does NOT delete localStorage on the client side.
    """
    from src.database.repositories import chat_history as repo
    
    db_session = await _get_db_session()
    if db_session is None:
        raise HTTPException(status_code=503, detail="Database unavailable.")
    
    synced = 0
    skipped = 0
    errors = 0
    
    try:
        async with db_session.begin():
            for s_payload in body.sessions:
                try:
                    # Dùng savepoint riêng cho từng session để lỗi ở một session
                    # chỉ rollback phần đó, không làm hỏng cả transaction sync.
                    async with db_session.begin_nested():
                        s_payload.title = repair_mojibake(s_payload.title)
                        exists = await repo.session_exists(
                            session=db_session,
                            session_id=s_payload.id,
                        )
                        
                        if not exists:
                            # New session — create it
                            await repo.create_or_update_session(
                                session=db_session,
                                session_id=s_payload.id,
                                title=s_payload.title,
                                hidden=s_payload.hidden,
                            )
                        
                        # Get existing message IDs to avoid duplicates
                        existing_msg_ids = await repo.get_message_ids_for_session(
                            session=db_session,
                            session_id=s_payload.id,
                        )
                        
                        for idx, msg in enumerate(s_payload.messages):
                            msg.content = repair_mojibake(msg.content)
                            # Generate deterministic message ID from session+index
                            # to avoid duplicates across multiple syncs
                            msg_id = msg.id or f"{s_payload.id}_msg_{idx}"
                            
                            if msg_id in existing_msg_ids:
                                continue  # Already exists, skip
                            
                            # Convert JS timestamp (ms) to datetime
                            created_at = None
                            if msg.created_at:
                                try:
                                    created_at = datetime.fromtimestamp(
                                        msg.created_at / 1000, tz=timezone.utc
                                    )
                                except (ValueError, OSError):
                                    created_at = None
                            
                            await repo.save_message(
                                session=db_session,
                                session_id=s_payload.id,
                                role=msg.role,
                                content=msg.content,
                                message_id=msg_id,
                                sources=msg.sources,
                                metadata=msg.metadata,
                                created_at=created_at,
                            )
                        
                    synced += 1
                    
                except Exception as e:
                    logger.warning(
                        "Error syncing session %s: error_type=%s",
                        s_payload.id,
                        e.__class__.__name__,
                    )
                    errors += 1
        
        return SyncResponse(synced=synced, skipped=skipped, errors=errors)
    
    except Exception as e:
        _log_error_type("Sync failed:", e)
        raise HTTPException(status_code=500, detail="Sync failed.")
    finally:
        await db_session.close()
