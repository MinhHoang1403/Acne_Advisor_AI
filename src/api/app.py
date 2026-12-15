"""Điểm vào FastAPI: khởi tạo app, CORS, vòng đời tài nguyên và các endpoint vận hành.

File này chỉ giữ health/ready/live, ``/models`` và ``/retrieve`` (chẩn đoán). Các nhóm
endpoint nghiệp vụ nằm ở router riêng: ``chat_routes`` (hỏi đáp), ``session_routes``
(lịch sử chat), ``auth_routes`` (đăng nhập) và ``admin_routes`` (trang quản trị).
"""

import logging
import os
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware

# Nạp .env trước khi khởi tạo config/module phụ thuộc environment.
load_dotenv()

# API process sở hữu cấu hình logging cơ bản; payload/secret không được log.
_LOG_LEVEL_NAME = os.getenv("LOG_LEVEL", "INFO").strip().upper()
logging.basicConfig(
    level=getattr(logging, _LOG_LEVEL_NAME, logging.INFO),
    format="%(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

from src.api.admin_routes import resume_library_jobs, router as admin_router
from src.api.auth_routes import router as auth_router
from src.api.local_auth_routes import router as local_auth_router
from src.api.chat_routes import _log_error_type, router as chat_router
from src.api.schemas import HealthResponse, ModelsResponse, RetrieveResponse
from src.api.session_routes import router as session_router
from src.auth.identity import Principal, can_use_local_models, get_optional_principal, verify_csrf
from src.integrations.google_genai import close_shared_google_genai_clients
from src.observability.langfuse_sink import langfuse_backend_status, shutdown_langfuse
from src.retrieval.graph_retriever import Neo4jGraphStore
from src.retrieval.reranker import shutdown_reranker_executor
from src.retrieval.service import warm_graph_channel, warm_process_reranker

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


def _env_enabled(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


app = FastAPI(
    title="Acne Advisor AI API",
    description=(
        "REST API for Acne Advisor AI, a Vietnamese evidence-grounded acne "
        "information and advisory assistant using bounded Agentic RAG"
    ),
    version="0.1.0",
    # Mọi request thay đổi trạng thái đều qua kiểm tra CSRF (header tùy biến + Origin).
    dependencies=[Depends(verify_csrf)],
)
app.include_router(auth_router)
app.include_router(local_auth_router)
app.include_router(admin_router)
app.include_router(chat_router)
app.include_router(session_router)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=parse_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def shutdown_runtime_connections():
    """Đóng kết nối Redis, Qdrant và PostgreSQL khi tắt process."""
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


app.router.add_event_handler("shutdown", shutdown_langfuse)
app.router.add_event_handler("shutdown", shutdown_reranker_executor)
app.router.add_event_handler("shutdown", Neo4jGraphStore.close_shared_driver)
app.router.add_event_handler("shutdown", close_shared_google_genai_clients)
app.router.add_event_handler("shutdown", shutdown_runtime_connections)
app.router.add_event_handler("startup", warm_process_reranker)
app.router.add_event_handler("startup", warm_graph_channel)
app.router.add_event_handler("startup", resume_library_jobs)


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
async def list_models(principal: Optional[Principal] = Depends(get_optional_principal)):
    """Danh sách model người gọi được chọn; model cục bộ (Ollama) chỉ trả cho admin."""
    from src.agent.llm.ollama_client import list_ollama_models
    from src.agent.llm.provider import canonical_gemini_model, parse_google_fallback_models

    gemini_model = canonical_gemini_model()
    gemini_fallback_models = parse_google_fallback_models(primary_model=gemini_model)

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
    if can_use_local_models(principal):
        # Chỉ hỏi Ollama khi người gọi được phép chọn, tránh gọi mạng thừa cho khách.
        ollama_models = await list_ollama_models()
        configured_ollama_model = os.getenv("OLLAMA_MODEL", "qwen3:8b").strip() or "qwen3:8b"
        short_ollama_names = {str(m).split(":")[0] for m in ollama_models if m}
        ollama_available = (
            configured_ollama_model in ollama_models
            or configured_ollama_model in short_ollama_names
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

