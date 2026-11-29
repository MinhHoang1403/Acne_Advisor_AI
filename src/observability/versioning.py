"""Tạo manifest deterministic, không chứa secret cho các runtime contract.

Manifest là identity đầu vào của exact cache và observability. Fingerprint được
tính từ canonical JSON (sort key, separator cố định), SHA-256 rồi lấy 24 ký tự
hex đầu. Nó phát hiện thay đổi contract để phân vùng cache; không phải chữ ký bảo
mật và không đo compatibility ngữ nghĩa.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

from src.agent.safety_policy import SAFETY_POLICY_VERSION
from src.knowledge.versioning import (
    DEFAULT_ACTIVE_KNOWLEDGE_MANIFEST,
    resolve_active_knowledge_build_id,
)
from src.retrieval.contracts import (
    RERANK_PRUNE_MIN_SCORE_DEFAULT,
    RERANK_PRUNE_RELATIVE_RATIO_DEFAULT,
    RETRIEVAL_CONTEXT_MAX_CHARS_DEFAULT,
    retrieval_architecture_name,
)
from src.retrieval.graph_retriever import GRAPH_RAG_ENABLED_DEFAULT, GRAPH_RAG_WEIGHT_DEFAULT
from src.retrieval.reranker import canonical_reranker_precision

DEFAULT_ANSWER_CACHE_VERSION = "v10"
DEFAULT_ANSWER_FORMATTING_CONTRACT_VERSION = (
    "bounded_list_and_terminal_qualifier_formatting"
)
DEFAULT_SAFE_FALLBACK_FLOW_VERSION = "safe_fallback_flow_v5"
DEFAULT_PROMPT_VERSION = "requested_scope_medical_prompt"
DEFAULT_EVIDENCE_GROUNDING_VERSION = "evidence_grounded_runtime_v2"
DEFAULT_SOURCE_NORMALIZATION_VERSION = "source_normalization_v2"
LEGACY_ANSWER_CACHE_VERSIONS = {f"v{version}" for version in range(1, 10)}
LEGACY_ANSWER_FORMATTING_CONTRACT_VERSIONS = {
    f"answer_formatting_contract_v{version}" for version in range(1, 17)
}
LEGACY_PROMPT_VERSIONS = {f"medical_prompt_v{version}" for version in range(1, 7)}
ARCHITECTURE_VERSION = "minimal_agentic_rag_v1"
ARCHITECTURE_FROZEN = True

_SECRET_KEY_MARKERS = (
    "api_key",
    "token",
    "password",
    "secret",
    "authorization",
    "bearer",
    "cookie",
)


def build_pipeline_version_manifest(
    settings: Mapping[str, Any] | None = None,
    *,
    knowledge_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Tạo runtime contract ổn định tham gia vào cache identity."""

    settings = settings or {}

    def value(name: str, default: Any = "") -> Any:
        return settings[name] if name in settings else os.getenv(name, default)

    reranker_enabled = _env_bool(value("RERANKER_ENABLED", "false"), False)
    reranker_model = str(value("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3") or "").strip()
    reranker_precision = canonical_reranker_precision(value("RERANKER_PRECISION", "bfloat16"))
    # Dùng chung default với retriever: nếu lệch, fingerprint sẽ ghi GraphRAG tắt trong khi
    # retriever vẫn bật kênh Graph, làm cache identity không còn phản ánh đúng pipeline.
    graph_rag_enabled = _env_bool(value("GRAPH_RAG_ENABLED", None), GRAPH_RAG_ENABLED_DEFAULT)
    graph_rag_weight = _env_float(
        value("GRAPH_RAG_WEIGHT", GRAPH_RAG_WEIGHT_DEFAULT), GRAPH_RAG_WEIGHT_DEFAULT
    )
    graph_rag_neighbor_expansion = _env_bool(
        value("GRAPH_RAG_NEIGHBOR_EXPANSION_ENABLED", "true"), True
    )
    graph_rag_anchor_coverage = _env_bool(
        value("GRAPH_RAG_ANCHOR_COVERAGE_ENABLED", "true"), True
    )
    active_manifest_path = knowledge_manifest_path or DEFAULT_ACTIVE_KNOWLEDGE_MANIFEST
    active_build_id = resolve_active_knowledge_build_id(active_manifest_path)
    from src.ingestion.manifest import load_build_manifest

    active_knowledge_manifest = load_build_manifest(active_manifest_path)
    active_contracts = active_knowledge_manifest.get("contracts") or {}
    active_embedding_contract = active_contracts.get("embedding") or {}
    active_bm25_contract = active_contracts.get("bm25") or {}
    manifest = {
        "phase": "production",
        "architecture_version": ARCHITECTURE_VERSION,
        "architecture_frozen": ARCHITECTURE_FROZEN,
        "orchestrator": "langgraph",
        "retrieval_architecture": retrieval_architecture_name(
            graph_enabled=graph_rag_enabled,
            reranker_enabled=reranker_enabled,
        ),
        "dense_vector_name": "dense",
        "bm25_vector_name": "bm25",
        "rrf_k": 60,
        "rrf_dense_weight": 1.0,
        "rrf_bm25_weight": 1.0,
        "graph_rag": {
            "enabled": graph_rag_enabled,
            "weight": round(graph_rag_weight, 4) if graph_rag_enabled else None,
            "neighbor_expansion": graph_rag_neighbor_expansion if graph_rag_enabled else False,
            "anchor_coverage": graph_rag_anchor_coverage if graph_rag_enabled else False,
        },
        "reranker": {
            "enabled": reranker_enabled,
            "model": reranker_model if reranker_enabled else None,
            "precision": reranker_precision,
        },
        # Ngưỡng lọc đuôi sau rerank quyết định đoạn nào được đóng gói, nên phải nằm
        # trong cache identity; nếu không, đổi ngưỡng vẫn trả câu trả lời cache cũ.
        "rerank_pruning": (
            {
                "min_score": _bounded_unit_float(
                    value("RETRIEVAL_RERANK_MIN_SCORE", RERANK_PRUNE_MIN_SCORE_DEFAULT),
                    RERANK_PRUNE_MIN_SCORE_DEFAULT,
                ),
                "relative_ratio": _bounded_unit_float(
                    value(
                        "RETRIEVAL_RERANK_RELATIVE_RATIO", RERANK_PRUNE_RELATIVE_RATIO_DEFAULT
                    ),
                    RERANK_PRUNE_RELATIVE_RATIO_DEFAULT,
                ),
            }
            if reranker_enabled
            else None
        ),
        "context_packer_version": "bounded_whole_chunk_admission",
        "retrieval_candidate_limit": _env_int(value("RETRIEVAL_CANDIDATE_LIMIT", "16"), 16),
        "retrieval_context_max_items": _env_int(value("RETRIEVAL_CONTEXT_MAX_ITEMS", "9"), 9),
        "retrieval_context_max_chars": _env_int(
            value("RETRIEVAL_CONTEXT_MAX_CHARS", RETRIEVAL_CONTEXT_MAX_CHARS_DEFAULT),
            RETRIEVAL_CONTEXT_MAX_CHARS_DEFAULT,
        ),
        "max_retrieval_attempts": 2,
        "retry_evidence_policy": "retain_deduplicate_retry_query_rerank_repack",
        "agent_decision_version": "direct_proposition_support_action_decision",
        "abstention_policy_version": "deterministic_no_answer_generation_v1",
        "evidence_contract_version": "provenance_complete_evidence_presence_v2",
        "evidence_grounding_version": _effective_contract_version(
            value("EVIDENCE_GROUNDING_VERSION", DEFAULT_EVIDENCE_GROUNDING_VERSION),
            legacy={"evidence_grounded_runtime_v1"},
            default=DEFAULT_EVIDENCE_GROUNDING_VERSION,
        ),
        "answer_validation_version": "structural_provenance_requested_entity_scope",
        "answer_formatting_contract_version": _effective_answer_formatting_contract_version(
            value(
                "ANSWER_FORMATTING_CONTRACT_VERSION",
                DEFAULT_ANSWER_FORMATTING_CONTRACT_VERSION,
            )
        ),
        "safety_policy_version": SAFETY_POLICY_VERSION,
        "safe_fallback_flow_version": _effective_contract_version(
            value("SAFE_FALLBACK_FLOW_VERSION", DEFAULT_SAFE_FALLBACK_FLOW_VERSION),
            legacy={
                "safe_fallback_flow_v1",
                "safe_fallback_flow_v2",
                "safe_fallback_flow_v3",
                "safe_fallback_flow_v4",
            },
            default=DEFAULT_SAFE_FALLBACK_FLOW_VERSION,
        ),
        "runtime_resilience_version": "bounded_retry_runtime_v1",
        "llm_fallback_policy_version": value(
            "LLM_FALLBACK_POLICY_VERSION", "llm_fallback_policy_v3"
        ),
        "google_genai_sdk_version": value("GOOGLE_GENAI_SDK_VERSION", "google_genai_sdk_v1"),
        "google_model": value("GOOGLE_MODEL", "gemini-3.5-flash-lite")
        or "gemini-3.5-flash-lite",
        "google_fallback_models": _csv_list(
            value("GOOGLE_FALLBACK_MODELS", "gemini-3.1-flash-lite")
        ),
        "ollama_model": value("OLLAMA_MODEL", "qwen3:8b") or "qwen3:8b",
        "answer_cache_version": _effective_answer_cache_version(
            value("CACHE_ANSWER_VERSION", None)
        ),
        "cache_schema_version": value("CACHE_SCHEMA_VERSION", "v3"),
        "embedding_model": value("EMBEDDING_MODEL", "models/gemini-embedding-2"),
        "embedding_dimensions": _env_int(value("EMBEDDING_DIMENSIONS", "3072"), 3072),
        "knowledge_embedding_contract_id": active_embedding_contract.get("id"),
        "knowledge_bm25_contract_id": active_bm25_contract.get("id"),
        "qdrant_collection_name": _runtime_chunk_collection_name(settings),
        "kb_version": active_build_id,
        "prompt_version": _effective_prompt_version(
            value("PROMPT_VERSION", DEFAULT_PROMPT_VERSION)
        ),
        "taxonomy_version": value("TAXONOMY_VERSION", "acne_taxonomy_2026_08"),
        "neo4j_schema_version": value("NEO4J_SCHEMA_VERSION", "neo4j_schema_v1"),
        "source_normalization_version": _effective_contract_version(
            value("SOURCE_NORMALIZATION_VERSION", DEFAULT_SOURCE_NORMALIZATION_VERSION),
            legacy={"source_normalization_v1"},
            default=DEFAULT_SOURCE_NORMALIZATION_VERSION,
        ),
        "conversation_context_version": "bounded_conversation_context_v1",
        "performance_instrumentation_version": value(
            "PERFORMANCE_INSTRUMENTATION_VERSION", "performance_instrumentation_v1"
        ),
        "reproducible_environment_version": value(
            "REPRODUCIBLE_ENVIRONMENT_VERSION", "reproducible_environment_v1"
        ),
        "end_to_end_release_readiness_version": value(
            "END_TO_END_RELEASE_READINESS_VERSION", "end_to_end_release_readiness_v1"
        ),
    }
    return _strip_secret_keys(manifest)


def compute_pipeline_fingerprint(manifest: dict[str, Any]) -> str:
    """Hash canonical secret-free manifest thành fingerprint 96-bit dạng hex."""
    safe = _strip_secret_keys(manifest)
    payload = json.dumps(safe, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def current_pipeline_fingerprint() -> str:
    return compute_pipeline_fingerprint(build_pipeline_version_manifest())


def get_answer_cache_version(settings: Mapping[str, Any] | None = None) -> str:
    settings = settings or {}
    configured = settings.get("CACHE_ANSWER_VERSION")
    if configured is None:
        configured = os.getenv("CACHE_ANSWER_VERSION")
    return _effective_answer_cache_version(configured)


def pipeline_manifest_summary(manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Chọn tập field ngắn gọn để hiển thị/debug mà không đổi fingerprint."""
    manifest = manifest or build_pipeline_version_manifest()
    keys = (
        "phase",
        "architecture_version",
        "architecture_frozen",
        "orchestrator",
        "retrieval_architecture",
        "rrf_k",
        "reranker",
        "context_packer_version",
        "max_retrieval_attempts",
        "retry_evidence_policy",
        "evidence_contract_version",
        "evidence_grounding_version",
        "answer_validation_version",
        "answer_formatting_contract_version",
        "agent_decision_version",
        "safety_policy_version",
        "safe_fallback_flow_version",
        "runtime_resilience_version",
        "end_to_end_release_readiness_version",
        "answer_cache_version",
        "embedding_model",
        "embedding_dimensions",
        "qdrant_collection_name",
        "kb_version",
        "prompt_version",
    )
    return {key: manifest.get(key) for key in keys}


def _effective_answer_cache_version(configured: Any) -> str:
    text = str(configured or "").strip()
    if not text or text.lower() in LEGACY_ANSWER_CACHE_VERSIONS:
        return DEFAULT_ANSWER_CACHE_VERSION
    return text


def _effective_answer_formatting_contract_version(configured: Any) -> str:
    text = str(configured or "").strip()
    if not text or text.lower() in LEGACY_ANSWER_FORMATTING_CONTRACT_VERSIONS:
        return DEFAULT_ANSWER_FORMATTING_CONTRACT_VERSION
    return text


def _effective_prompt_version(configured: Any) -> str:
    text = str(configured or "").strip()
    if not text or text.lower() in LEGACY_PROMPT_VERSIONS:
        return DEFAULT_PROMPT_VERSION
    return text


def _effective_contract_version(configured: Any, *, legacy: set[str], default: str) -> str:
    text = str(configured or "").strip()
    if not text or text.casefold() in {value.casefold() for value in legacy}:
        return default
    return text


def _env_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _env_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _bounded_unit_float(value: Any, default: float) -> float:
    """Đọc số thực và kẹp vào [0, 1] giống hệt cách retriever đọc biến môi trường."""

    return round(min(1.0, max(0.0, _env_float(value, default))), 4)


def _env_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    text = str(value).strip().casefold()
    if not text:
        return default
    return text in {"1", "true", "yes", "on"}


def _csv_list(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        parts = value
    else:
        parts = str(value or "").split(",")
    return [str(part).strip() for part in parts if str(part).strip()]


def _strip_secret_keys(data: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in data.items()
        if not any(marker in key.casefold() for marker in _SECRET_KEY_MARKERS)
    }


def _runtime_chunk_collection_name(settings: Mapping[str, Any]) -> str:
    return str(
        settings.get("QDRANT_COLLECTION_NAME")
        or os.getenv("QDRANT_COLLECTION_NAME")
        or "acne_knowledge"
    )


__all__ = [
    "DEFAULT_ANSWER_CACHE_VERSION",
    "ARCHITECTURE_FROZEN",
    "ARCHITECTURE_VERSION",
    "build_pipeline_version_manifest",
    "compute_pipeline_fingerprint",
    "current_pipeline_fingerprint",
    "get_answer_cache_version",
    "pipeline_manifest_summary",
]
