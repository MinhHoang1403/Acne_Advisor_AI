"""Preflight check cho API, retrieval và generation dependencies."""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from src.ingestion.manifest import load_build_manifest
from src.knowledge.versioning import (
    DEFAULT_ACTIVE_KNOWLEDGE_MANIFEST,
    resolve_active_knowledge_build_id,
)


logger = logging.getLogger(__name__)

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "acne_knowledge")
EMBEDDING_DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS", "3072"))
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")
PREFLIGHT_CHECK_TIMEOUT_SECONDS = float(os.getenv("PREFLIGHT_CHECK_TIMEOUT_SECONDS", "4.0"))
REQUIRED_CORE_CHECKS = ("qdrant", "embedding", "generation")


def _safe_dependency_error(service: str, exc: Exception) -> str:
    """Mô tả dependency check lỗi mà không trả raw connection details."""

    logger.warning(
        "Preflight dependency unavailable: service=%s error_type=%s",
        service,
        exc.__class__.__name__,
    )
    return f"{service} unavailable ({exc.__class__.__name__})."


def _preload_check_dependencies() -> None:
    """Tránh concurrent cold import tiêu hết health-check budget hữu hạn."""

    for module_name in (
        "src.database.connection",
        "src.cache.redis_cache",
        "src.database.vector_store",
        "qdrant_client",
        "neo4j",
    ):
        try:
            importlib.import_module(module_name)
        except Exception as exc:
            # The corresponding check owns the actionable availability error.
            logger.debug(
                "Preflight dependency preload failed for %s: error_type=%s",
                module_name,
                exc.__class__.__name__,
            )


@dataclass
class CheckResult:
    status: str
    detail: str = ""
    extra: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"status": self.status}
        if self.detail:
            data["detail"] = self.detail
        if self.extra:
            data.update(self.extra)
        return data


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name, "").strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "on"}


def _normalize_provider(value: str | None) -> str:
    provider = (value or "gemini").strip().lower()
    return "ollama" if provider == "local" else provider


def get_runtime_provider_requirements() -> dict[str, Any]:
    """Mô tả generation runtime đã cấu hình mà không probe paid provider.

    Gemini là runtime provider mặc định. Ollama fallback cơ hội chỉ được chọn khi
    local model available nên không tự biến Ollama thành core health dependency.
    Ollama chỉ bắt buộc khi được cấu hình tường minh làm primary hoặc required
    local fallback.
    """

    provider = _normalize_provider(os.getenv("LLM_PROVIDER", "gemini"))
    fallback_enabled = _env_bool("LLM_PROVIDER_FALLBACK_ENABLED")
    fallback_provider = _normalize_provider(os.getenv("LLM_FALLBACK_PROVIDER", "ollama"))
    ollama_required = provider == "ollama" or (
        fallback_enabled and fallback_provider == "ollama"
    )
    if provider == "ollama":
        reason = "configured primary provider is ollama"
    elif fallback_enabled and fallback_provider == "ollama":
        reason = "configured fallback explicitly requires ollama"
    else:
        reason = "gemini runtime uses Ollama only as an opportunistic fallback"
    return {
        "provider": provider,
        "fallback_enabled": fallback_enabled,
        "fallback_provider": fallback_provider if fallback_enabled else None,
        "ollama_required": ollama_required,
        "ollama_requirement_reason": reason,
    }


def check_generation_provider(
    requirements: dict[str, Any],
    ollama: CheckResult,
) -> CheckResult:
    """Kiểm primary generation provider mà không gửi chat request."""

    provider = requirements["provider"]
    if provider == "gemini":
        if os.getenv("GOOGLE_API_KEY", "").strip():
            return CheckResult(
                "ok",
                "Gemini is configured; external provider connectivity is not probed by health.",
                {"provider": "gemini", "connectivity_probed": False},
            )
        return CheckResult(
            "unavailable",
            "GOOGLE_API_KEY is not configured for the default Gemini runtime.",
            {"provider": "gemini", "connectivity_probed": False},
        )
    if provider == "ollama":
        if ollama.status == "ok":
            return CheckResult(
                "ok",
                "Ollama service and model presence are verified; generation is not probed by health.",
                {
                    "provider": "ollama",
                    "connectivity_probed": True,
                    "generation_probed": False,
                },
            )
        return CheckResult(
            "unavailable",
            f"Configured Ollama runtime is unavailable: {ollama.detail or ollama.status}",
            {"provider": "ollama", "connectivity_probed": True},
        )
    return CheckResult(
        "unavailable",
        f"Unsupported configured runtime provider: {provider}",
        {"provider": provider, "connectivity_probed": False},
    )


def check_embedding_provider() -> CheckResult:
    """Kiểm query-embedding config mà không tiêu provider quota."""

    model = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-2")
    if not os.getenv("GOOGLE_API_KEY", "").strip():
        return CheckResult(
            "unavailable",
            "GOOGLE_API_KEY is not configured for query embedding.",
            {"model": model, "connectivity_probed": False},
        )
    try:
        importlib.import_module("src.integrations.google_genai")
    except Exception as exc:
        return CheckResult("unavailable", _safe_dependency_error("Embedding adapter", exc))
    return CheckResult(
        "ok",
        "Query embedding is configured; external connectivity is not probed by health.",
        {
            "model": model,
            "dimensions": EMBEDDING_DIMENSIONS,
            "connectivity_probed": False,
        },
    )


async def check_postgres() -> CheckResult:
    try:
        from src.database.connection import engine

        async with engine.connect() as conn:
            await conn.exec_driver_sql("SELECT 1")
        return CheckResult("ok")
    except Exception as exc:
        return CheckResult("unavailable", _safe_dependency_error("PostgreSQL", exc))


async def check_redis() -> CheckResult:
    try:
        from src.cache.redis_cache import ping_redis

        return CheckResult("ok" if await ping_redis() else "unavailable")
    except Exception as exc:
        return CheckResult("unavailable", _safe_dependency_error("Redis", exc))


def _get_named_config(config: Any, name: str) -> Any | None:
    if config is None:
        return None
    if isinstance(config, dict):
        return config.get(name)
    if hasattr(config, "get"):
        return config.get(name)
    return None


async def check_qdrant() -> CheckResult:
    try:
        from qdrant_client import AsyncQdrantClient
        from src.database.vector_store import qdrant_client_kwargs

        client = AsyncQdrantClient(**qdrant_client_kwargs())
        try:
            info = await client.get_collection(collection_name=QDRANT_COLLECTION_NAME)
            params = info.config.params
            if isinstance(params, dict):
                vectors_config = params.get("vectors")
                sparse_vectors_config = params.get("sparse_vectors")
            else:
                vectors_config = getattr(params, "vectors", None)
                sparse_vectors_config = getattr(params, "sparse_vectors", None)

            dense_config = _get_named_config(vectors_config, "dense")
            bm25_config = _get_named_config(sparse_vectors_config, "bm25")
            errors: list[str] = []

            manifest = load_build_manifest(DEFAULT_ACTIVE_KNOWLEDGE_MANIFEST)
            build_id = resolve_active_knowledge_build_id(
                DEFAULT_ACTIVE_KNOWLEDGE_MANIFEST
            )
            collections = manifest.get("collections") or {}
            logical_collection = str(collections.get("knowledge_logical") or "")
            expected_target = str(collections.get("knowledge_physical") or "")
            aliases = {
                str(alias.alias_name): str(alias.collection_name)
                for alias in (await client.get_aliases()).aliases
            }
            active_target = aliases.get(logical_collection)
            if active_target != expected_target:
                errors.append(
                    f"alias {logical_collection} resolves to {active_target!r}, "
                    f"expected {expected_target!r}"
                )

            if dense_config is None:
                errors.append("missing named vector dense")
                dense_size = None
            else:
                dense_size = (
                    dense_config.get("size")
                    if isinstance(dense_config, dict)
                    else getattr(dense_config, "size", None)
                )
                if dense_size != EMBEDDING_DIMENSIONS:
                    errors.append(f"dense dim {dense_size} != {EMBEDDING_DIMENSIONS}")

            if bm25_config is None:
                errors.append("missing sparse vector bm25")

            points_count = getattr(info, "points_count", None)
            extra = {
                "collection": QDRANT_COLLECTION_NAME,
                "dense_dim": dense_size,
                "has_bm25": bm25_config is not None,
                "points_count": points_count,
                "knowledge_build_id": build_id,
                "active_alias_target": active_target,
            }
            if errors:
                return CheckResult("schema_mismatch", "; ".join(errors), extra)
            return CheckResult("ok", extra=extra)
        finally:
            await client.close()
    except Exception as exc:
        return CheckResult(
            "unavailable",
            _safe_dependency_error("Qdrant", exc)
            + " Check QDRANT_URL and QDRANT_API_KEY.",
        )


def _neo4j_preflight_config() -> tuple[str, str, str]:
    uri = os.getenv("NEO4J_URI", NEO4J_URI).strip() or NEO4J_URI
    user = os.getenv("NEO4J_USERNAME", "").strip()
    password = os.getenv("NEO4J_PASSWORD", "").strip()
    auth_env = os.getenv("NEO4J_AUTH", "").strip()
    if (not user or not password) and "/" in auth_env:
        parsed_user, parsed_pass = auth_env.split("/", 1)
        user = user or parsed_user.strip()
        password = password or parsed_pass.strip()
    return uri, (user or NEO4J_USERNAME), (password or NEO4J_PASSWORD)


async def check_neo4j() -> CheckResult:
    try:
        from neo4j import AsyncGraphDatabase

        uri, user, password = _neo4j_preflight_config()
        driver = AsyncGraphDatabase.driver(
            uri,
            auth=(user, password),
        )
        try:
            await driver.verify_connectivity()
            async with driver.session() as session:
                result = await session.run(
                    "MATCH (n) RETURN count(n) AS nodes LIMIT 1"
                )
                record = await result.single()
            return CheckResult("ok", extra={"nodes": record["nodes"] if record else None})
        finally:
            await driver.close()
    except Exception as exc:
        return CheckResult("unavailable", _safe_dependency_error("Neo4j", exc))


def _http_get_json(url: str, timeout: float = 5.0) -> Any:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8")
    return json.loads(body) if body else {}


async def check_ollama() -> CheckResult:
    try:
        data = await asyncio.to_thread(
            _http_get_json,
            f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags",
        )
        models = data.get("models", []) if isinstance(data, dict) else []
        names = {
            str(model.get("name", ""))
            for model in models
            if isinstance(model, dict)
        }
        short_names = {name.split(":")[0] for name in names}
        if OLLAMA_MODEL not in names and OLLAMA_MODEL not in short_names:
            return CheckResult(
                "model_missing",
                f"{OLLAMA_MODEL} not found",
                {"available_models": sorted(names)},
            )
        return CheckResult(
            "ok",
            "Ollama tags endpoint and model presence verified; generation is not probed.",
            {
                "model": OLLAMA_MODEL,
                "model_list_probed": True,
                "generation_probed": False,
            },
        )
    except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return CheckResult("unavailable", _safe_dependency_error("Ollama", exc))


def check_reranker() -> CheckResult:
    """Báo thiết bị/độ chính xác reranker đang chạy thật, không nạp model trong health.

    Reranker có cơ chế tự hạ cấp (CUDA -> CPU, bfloat16 -> float32) để hệ thống
    vẫn chạy. Trên CPU, BGE reranker thường vượt timeout nên mọi request âm thầm
    quay về thứ tự RRF; trước đây ``/health`` không cho thấy điều này. Check là
    tùy chọn (không đổi trạng thái tổng) vì hệ thống vẫn trả lời được, nhưng
    ``degraded`` giúp phát hiện ngay container thiếu GPU.
    """

    from src.retrieval import service as retrieval_service
    from src.retrieval.reranker import RerankerSettings

    settings = RerankerSettings.from_env()
    if not settings.enabled:
        return CheckResult("disabled", "Local reranker is disabled by configuration.")
    scorer = retrieval_service._process_reranker
    if scorer is None or getattr(scorer, "_model", None) is None:
        return CheckResult(
            "not_loaded",
            "Local reranker has not been loaded in this process yet.",
            {"model": settings.model_name, "requested_device": settings.device},
        )
    extra = {
        "model": getattr(scorer, "model_name", settings.model_name),
        "requested_device": getattr(scorer, "requested_device", settings.device),
        "device": getattr(scorer, "device", None),
        "requested_precision": getattr(scorer, "requested_precision", settings.precision),
        "precision": getattr(scorer, "precision", None),
    }
    fallback_reason = getattr(scorer, "device_fallback_reason", None) or getattr(
        scorer, "precision_fallback_reason", None
    )
    if fallback_reason:
        extra["fallback_reason"] = fallback_reason
        return CheckResult(
            "degraded",
            "Local reranker runs on a fallback device/precision; reranking may exceed its timeout.",
            extra,
        )
    return CheckResult("ok", "Local reranker is loaded on the requested device.", extra)


async def _bounded_check(name: str, check_coro: Any) -> CheckResult:
    try:
        return await asyncio.wait_for(check_coro, timeout=PREFLIGHT_CHECK_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        return CheckResult("timeout", f"{name} health check exceeded {PREFLIGHT_CHECK_TIMEOUT_SECONDS:.1f}s")


async def run_runtime_preflight() -> dict[str, Any]:
    _preload_check_dependencies()
    postgres, qdrant, neo4j, redis, ollama = await asyncio.gather(
        _bounded_check("postgres", check_postgres()),
        _bounded_check("qdrant", check_qdrant()),
        _bounded_check("neo4j", check_neo4j()),
        _bounded_check("redis", check_redis()),
        _bounded_check("ollama", check_ollama()),
    )
    requirements = get_runtime_provider_requirements()
    generation = check_generation_provider(requirements, ollama)
    embedding = check_embedding_provider()
    ollama_data = ollama.to_dict()
    ollama_data.update(
        {
            "required": requirements["ollama_required"],
            "optional": not requirements["ollama_required"],
            "requirement_reason": requirements["ollama_requirement_reason"],
        }
    )
    checks = {
        "postgres": {**postgres.to_dict(), "required": False, "optional": True},
        "qdrant": {**qdrant.to_dict(), "required": True, "optional": False},
        "neo4j": {**neo4j.to_dict(), "required": False, "optional": True},
        "redis": {**redis.to_dict(), "required": False, "optional": True},
        "ollama": ollama_data,
        "embedding": {**embedding.to_dict(), "required": True, "optional": False},
        "generation": {**generation.to_dict(), "required": True, "optional": False},
        "reranker": {**check_reranker().to_dict(), "required": False, "optional": True},
    }
    check_results = {
        "qdrant": qdrant,
        "embedding": embedding,
        "generation": generation,
    }
    required = [check_results[name] for name in REQUIRED_CORE_CHECKS]
    if requirements["ollama_required"]:
        required.append(ollama)
    overall = "ok" if all(check.status == "ok" for check in required) else "degraded"
    return {"status": overall, "checks": checks}
