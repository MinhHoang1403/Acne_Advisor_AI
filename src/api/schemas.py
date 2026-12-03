"""Schema Pydantic của HTTP API (request/response) dùng chung cho các endpoint."""

from __future__ import annotations

import uuid
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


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
