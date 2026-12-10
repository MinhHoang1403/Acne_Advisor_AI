"""
tests/api/test_api_health.py – API Health Endpoint Tests
"""

from __future__ import annotations

import json
import uuid

import pytest
from httpx import ASGITransport, AsyncClient

from src.api.app import app, parse_cors_origins


@pytest.mark.asyncio
@pytest.mark.parametrize("status,expected_http", [("ok", 200), ("degraded", 503)])
async def test_readiness_status_and_dependency_free_liveness(monkeypatch, status, expected_http):
    calls = []

    async def preflight():
        calls.append(True)
        return {"status": status, "checks": {
            name: {"status": "ok"} for name in ("postgres", "qdrant", "neo4j", "redis", "ollama")
        }}

    monkeypatch.setattr("src.api.preflight.run_runtime_preflight", preflight)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        live = await client.get("/live")
        assert live.status_code == 200
        assert calls == []
        ready = await client.get("/ready")
        assert ready.status_code == expected_http
        assert ready.json()["status"] == status
        assert len(calls) == 1


@pytest.mark.asyncio
async def test_health_returns_ok(monkeypatch):
    async def fake_preflight():
        return {
            "status": "ok",
            "checks": {
                "postgres": {"status": "ok"},
                "qdrant": {"status": "ok"},
                "neo4j": {"status": "ok"},
                "redis": {"status": "ok"},
                "ollama": {"status": "ok"},
            },
        }

    monkeypatch.setattr("src.api.preflight.run_runtime_preflight", fake_preflight)

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "acne-advisor-api"


@pytest.mark.asyncio
async def test_health_returns_degraded_with_reachable_backend(monkeypatch):
    async def fake_preflight():
        return {
            "status": "degraded",
            "checks": {
                "postgres": {"status": "ok"},
                "qdrant": {"status": "unavailable"},
                "neo4j": {"status": "ok"},
                "redis": {"status": "ok"},
                "ollama": {"status": "ok"},
            },
        }

    monkeypatch.setattr("src.api.preflight.run_runtime_preflight", fake_preflight)

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "degraded"
    assert data["qdrant"] == "unavailable"
    assert data["checks"]["qdrant"]["status"] == "unavailable"


@pytest.mark.asyncio
async def test_health_reports_optional_ollama_without_degrading_core_runtime(monkeypatch):
    async def fake_preflight():
        return {
            "status": "ok",
            "checks": {
                "postgres": {"status": "ok"},
                "qdrant": {"status": "ok"},
                "neo4j": {"status": "ok"},
                "redis": {"status": "ok"},
                "ollama": {
                    "status": "unavailable",
                    "optional": True,
                    "required": False,
                    "requirement_reason": "gemini runtime uses Ollama only as an opportunistic fallback",
                },
                "generation": {"status": "ok", "provider": "gemini"},
            },
        }

    monkeypatch.setattr("src.api.preflight.run_runtime_preflight", fake_preflight)

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["ollama"] == "unavailable"
    assert data["checks"]["ollama"]["optional"] is True


def test_parse_cors_origins_defaults_and_dedupes():
    origins = parse_cors_origins(" http://localhost:5173/, http://127.0.0.1:5173, http://localhost:5173, * ")

    assert origins == ["http://localhost:5173", "http://127.0.0.1:5173"]


def test_used_retrieval_reflects_actual_runtime_path():
    from src.api.chat_routes import _used_retrieval

    assert _used_retrieval({"retrieval_attempt": 1, "retrieval_status": "ok"}, True) is True
    assert _used_retrieval({"cache_hit": True, "retrieval_status": "ok"}, True) is False
    assert _used_retrieval({"retrieval_status": "not_started"}, True) is False
    assert _used_retrieval({"retrieval_attempt": 1}, False) is False


@pytest.mark.asyncio
async def test_cors_allows_localhost_and_127(monkeypatch):
    async def fake_preflight():
        return {
            "status": "ok",
            "checks": {
                "postgres": {"status": "ok"},
                "qdrant": {"status": "ok"},
                "neo4j": {"status": "ok"},
                "redis": {"status": "ok"},
                "ollama": {"status": "ok"},
            },
        }

    monkeypatch.setattr("src.api.preflight.run_runtime_preflight", fake_preflight)

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        localhost = await client.options(
            "/health",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        loopback = await client.options(
            "/health",
            headers={
                "Origin": "http://127.0.0.1:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        unknown = await client.options(
            "/health",
            headers={
                "Origin": "http://malicious.local:5173",
                "Access-Control-Request-Method": "GET",
            },
        )

    assert localhost.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert loopback.headers["access-control-allow-origin"] == "http://127.0.0.1:5173"
    assert "access-control-allow-origin" not in unknown.headers


@pytest.mark.asyncio
async def test_models_exposes_current_qwen3_8b_default(monkeypatch):
    async def fake_list_ollama_models():
        return ["qwen3:8b"]

    monkeypatch.setenv("GOOGLE_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GOOGLE_FALLBACK_MODELS", "gemini-3.1-flash-lite")
    monkeypatch.setattr(
        "src.agent.llm.ollama_client.list_ollama_models",
        fake_list_ollama_models,
    )

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        anonymous = await client.get("/models")
        # Model cục bộ chỉ trả cho admin (xem test quyền trong test_auth_and_ownership).
        monkeypatch.setattr("src.api.app.can_use_local_models", lambda principal: True)
        response = await client.get("/models")

    assert {item["provider"] for item in anonymous.json()["models"]} == {"gemini"}

    assert response.status_code == 200
    models = response.json()["models"]
    by_model = {item["model"]: item for item in models}
    assert response.json()["default_model"] == "gemini-3.5-flash-lite"
    assert by_model["gemini-3.5-flash-lite"]["display_name"] == "Gemini 3.5 Flash-Lite"
    assert by_model["gemini-3.5-flash-lite"]["is_default"] is True
    assert by_model["gemini-3.1-flash-lite"]["display_name"] == "Gemini 3.1 Flash-Lite"
    assert by_model["gemini-3.1-flash-lite"]["is_default"] is False
    assert by_model["qwen3:8b"]["available"] is True
    assert "qwen2.5:latest" not in by_model
    assert len(by_model) == len(models)


@pytest.mark.asyncio
async def test_chat_metadata_exposes_requested_and_actual_model(monkeypatch):
    async def fake_run_clinical_agent(**kwargs):
        assert kwargs["llm_provider"] == "gemini"
        assert kwargs["llm_model"] == "gemini-3.5-flash-lite"
        return {
            "answer": "Benzoyl peroxide không phải là kháng sinh.",
            "session_id": kwargs["session_id"],
            "sources": ["fixture.pdf"],
            "vector_contexts": [
                {"source_file": "fixture.pdf", "document_title": "Fixture Acne Guide"},
            ],
            "retrieval_status": "ok",
            "retrieval_attempt": 1,
            "fallback_applied": False,
            "fallback_type": "none",
            "fallback_cache_eligible": True,
            "is_in_domain": True,
            "guardrail": "in_domain",
            "cache_checked": True,
            "cache_hit": False,
            "cache_reason": "miss",
            "cache_metadata": {},
            "requested_provider": "gemini",
            "requested_model": "gemini-3.5-flash-lite",
            "actual_provider": "gemini",
            "actual_model": "gemini-3.1-flash-lite",
            "generation_invoked": True,
            "generation_provider": "gemini",
            "generation_model": "gemini-3.1-flash-lite",
            "agent_decision": {
                "action": "generate",
                "reason_code": "evidence_sufficient",
                "provider": "gemini",
                "model": "gemini-3.5-flash-lite",
            },
            "llm_fallback_used": True,
            "fallback_provider": "gemini",
            "fallback_model": "gemini-3.1-flash-lite",
            "fallback_reason": "quota_exhausted",
            "fallback_chain": [
                {
                    "provider": "gemini",
                    "model": "gemini-3.5-flash-lite",
                    "role": "primary",
                    "status": "failed",
                    "reason": "quota_exhausted",
                },
                {
                    "provider": "gemini",
                    "model": "gemini-3.1-flash-lite",
                    "role": "fallback",
                    "status": "success",
                },
            ],
            "pipeline_manifest": {"phase": "production", "answer_cache_version": "v9"},
            "pipeline_fingerprint": "fixture-fingerprint",
            "answer_quality_report": {"passed": True, "issues": []},
            "performance_timings": {"agent_total": 1.25},
        }

    async def fake_persist_chat_to_db(**kwargs):
        return None

    monkeypatch.setattr("src.api.chat_routes.run_clinical_agent", fake_run_clinical_agent)
    monkeypatch.setenv("API_DEBUG_METADATA", "true")
    monkeypatch.setattr("src.api.chat_routes._persist_chat_to_db", fake_persist_chat_to_db)

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/chat",
            json={
                "message": "Benzoyl peroxide có phải kháng sinh không?",
                "llm_provider": "gemini",
                "llm_model": "gemini-3.5-flash-lite",
                "allow_model_fallback": True,
            },
        )

    assert response.status_code == 200
    metadata = response.json()["metadata"]
    assert metadata["provider"] == "gemini"
    assert metadata["model"] == "gemini-3.1-flash-lite"
    assert metadata["requested_provider"] == "gemini"
    assert metadata["requested_model"] == "gemini-3.5-flash-lite"
    assert metadata["fallback_used"] is True
    assert metadata["fallback_reason"] == "quota_exhausted"
    assert metadata["fallback_chain"][1]["model"] == "gemini-3.1-flash-lite"
    assert metadata["response_origin"] == "llm"
    assert metadata["response_status"] == "generated"
    assert metadata["generation_invoked"] is True
    assert metadata["decision_provider"] == "gemini"
    assert metadata["decision_model"] == "gemini-3.5-flash-lite"
    assert metadata["generation_provider"] == "gemini"
    assert metadata["generation_model"] == "gemini-3.1-flash-lite"
    assert "guardrail_applied" not in metadata
    body = response.json()
    assert body["sources"] == ["Fixture Acne Guide"]
    assert body["source_metadata"][0]["source_id"] == "fixture.pdf"
    assert metadata["used_retrieval"] is True
    assert metadata["retrieval"] == "dense_bm25_rrf"
    timings = metadata["debug_metadata"]["performance_timings"]
    assert timings["agent_total"] == 1.25
    assert timings["persistence"] >= 0
    assert timings["total_request"] >= timings["persistence"]


@pytest.mark.asyncio
async def test_chat_metadata_preserves_non_generation_reason_without_fake_model(monkeypatch):
    persisted_metadata = []

    async def fake_run_clinical_agent(**kwargs):
        return {
            "answer": (
                "Mình chưa thể đưa ra câu trả lời đủ tin cậy cho câu hỏi này lúc này. "
                "Bạn có thể thử diễn đạt cụ thể hơn hoặc thử lại sau."
            ),
            "session_id": kwargs["session_id"],
            "sources": ["fixture.pdf"],
            "vector_contexts": [
                {"source_file": "fixture.pdf", "document_title": "Fixture Acne Guide"},
            ],
            "retrieval_status": "ok",
            "fallback_applied": True,
            "fallback_type": "no_retrieval_evidence",
            "fallback_reason_code": "insufficient_evidence",
            "fallback_cache_eligible": False,
            "generation_invoked": False,
            "generation_provider": None,
            "generation_model": None,
            "actual_provider": "system",
            "actual_model": None,
            "agent_decision": {
                "action": "abstain",
                "reason_code": "evidence_gap",
                "provider": "gemini",
                "model": "gemini-3.5-flash-lite",
            },
            "is_in_domain": True,
            "pipeline_manifest": {"phase": "production", "answer_cache_version": "v10"},
        }

    async def fake_persist_chat_to_db(**kwargs):
        persisted_metadata.append(kwargs["db_metadata"])

    monkeypatch.setattr("src.api.chat_routes.run_clinical_agent", fake_run_clinical_agent)
    monkeypatch.setattr("src.api.chat_routes._persist_chat_to_db", fake_persist_chat_to_db)

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/chat",
            json={"message": "Khi nào người bị mụn nên đi khám bác sĩ?"},
        )

    assert response.status_code == 200
    metadata = response.json()["metadata"]
    assert metadata["response_status"] == "not_generated"
    assert metadata["generation_invoked"] is False
    assert metadata["fallback_reason_code"] == "insufficient_evidence"
    assert metadata["fallback_reason_label"] == "Chưa đủ bằng chứng"
    assert metadata["decision_model"] == "gemini-3.5-flash-lite"
    assert metadata.get("generation_provider") is None
    assert metadata.get("generation_model") is None
    assert metadata["provider"] == "system"
    assert metadata.get("model") is None
    assert response.json()["sources"] == []
    assert response.json()["source_metadata"] == []
    assert metadata["used_retrieval"] is True
    assert persisted_metadata[0]["fallback_reason_code"] == "insufficient_evidence"
    assert persisted_metadata[0]["agent_decision"]["reason_code"] == "evidence_gap"
    assert metadata["history_saved"] is True


@pytest.mark.asyncio
async def test_chat_reports_history_not_saved_but_still_answers(monkeypatch):
    # Lưu lịch sử lỗi không được làm mất câu trả lời, nhưng client phải biết để cảnh báo.
    async def fake_run_clinical_agent(**kwargs):
        return {
            "answer": "Benzoyl peroxide không phải kháng sinh.",
            "session_id": kwargs["session_id"],
            "sources": [],
            "retrieval_status": "ok",
            "is_in_domain": True,
            "actual_provider": "gemini",
            "actual_model": "gemini-3.5-flash-lite",
            "pipeline_manifest": {"phase": "production", "answer_cache_version": "v10"},
        }

    async def failing_persist_chat_to_db(**kwargs):
        raise ConnectionError("database unavailable")

    monkeypatch.setattr("src.api.chat_routes.run_clinical_agent", fake_run_clinical_agent)
    monkeypatch.setattr("src.api.chat_routes._persist_chat_to_db", failing_persist_chat_to_db)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/chat", json={"message": "Benzoyl peroxide có phải kháng sinh không?"})

    assert response.status_code == 200
    assert response.json()["answer"] == "Benzoyl peroxide không phải kháng sinh."
    assert response.json()["metadata"]["history_saved"] is False


@pytest.mark.asyncio
async def test_chat_rejects_unknown_provider_before_runtime():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/chat",
            json={"message": "Mụn đầu đen là gì?", "llm_provider": "unknown-provider"},
        )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_chat_creates_and_propagates_canonical_request_id(monkeypatch, tmp_path):
    captured_agent: dict = {}
    captured_db: dict = {}
    query = "Benzoyl peroxide có phải kháng sinh không?"

    async def fake_run_clinical_agent(**kwargs):
        captured_agent.update(kwargs)
        return {
            "request_id": kwargs["request_id"],
            "answer": "Benzoyl peroxide không phải là kháng sinh.",
            "session_id": kwargs["session_id"],
            "sources": [],
            "retrieval_status": "no_evidence",
            "fallback_applied": False,
            "is_in_domain": True,
            "actual_provider": "gemini",
            "actual_model": "gemini-3.5-flash-lite",
            "generation_invoked": True,
            "generation_provider": "gemini",
            "generation_model": "gemini-3.5-flash-lite",
            "agent_decision": {
                "action": "generate",
                "provider": "gemini",
                "model": "gemini-3.5-flash-lite",
            },
            "pipeline_manifest": {"phase": "production", "kb_version": "test-build"},
            "pipeline_fingerprint": "test-fingerprint",
            "answer_quality_report": {"passed": True, "issues": []},
            "performance_timings": {"agent_total": 1.0},
        }

    async def fake_persist_chat_to_db(**kwargs):
        captured_db.update(kwargs)

    monkeypatch.setattr("src.api.chat_routes.run_clinical_agent", fake_run_clinical_agent)
    monkeypatch.setattr("src.api.chat_routes._persist_chat_to_db", fake_persist_chat_to_db)
    exported_events: list = []

    def capture_export(event, handle=None):
        exported_events.append(event)
        return True

    monkeypatch.setattr(
        "src.observability.trace_exporter.export_event_to_langfuse", capture_export
    )
    monkeypatch.setenv("OBSERVABILITY_ENABLED", "true")

    supplied_request_id = "79aa7410-b3bd-4431-9aed-609ff1ef9c20"
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/chat", json={"message": query, "request_id": supplied_request_id}
        )

    assert response.status_code == 200
    request_id = response.json()["metadata"]["request_id"]
    assert request_id == supplied_request_id
    assert str(uuid.UUID(request_id)) == request_id
    assert query not in request_id
    assert captured_agent["request_id"] == request_id
    assert captured_db["db_metadata"]["request_id"] == request_id
    assert captured_db["request_id"] == request_id

    assert len(exported_events) == 1
    event = exported_events[0].model_dump(mode="json")
    assert event["request_id"] == request_id
    assert event["summary"]["complete"] is True
    assert event["summary"]["timings_ms"]["agent_total"] == 1.0
    assert event["summary"]["timings_ms"]["persistence"] >= 0
    assert event["summary"]["timings_ms"]["total_request"] >= 0
    assert event["summary"]["pipeline_fingerprint"] == "test-fingerprint"
    assert event["summary"]["knowledge_build_id"] == "test-build"
    assert query not in json.dumps(event, ensure_ascii=False)


@pytest.mark.asyncio
async def test_observability_sink_failure_does_not_fail_chat(monkeypatch, tmp_path):
    async def fake_run_clinical_agent(**kwargs):
        return {
            "request_id": kwargs["request_id"],
            "answer": "Câu trả lời kiểm thử.",
            "session_id": kwargs["session_id"],
            "sources": [],
            "retrieval_status": "no_evidence",
            "fallback_applied": False,
            "is_in_domain": True,
            "actual_provider": "gemini",
            "actual_model": "gemini-3.5-flash-lite",
            "generation_invoked": True,
            "answer_quality_report": {"passed": True, "issues": []},
            "pipeline_manifest": {"phase": "production"},
            "performance_timings": {"agent_total": 1.0},
        }

    async def fake_persist_chat_to_db(**_kwargs):
        return None

    def broken_export(*_args, **_kwargs):
        raise OSError("sink unavailable")

    monkeypatch.setattr("src.api.chat_routes.run_clinical_agent", fake_run_clinical_agent)
    monkeypatch.setattr("src.api.chat_routes._persist_chat_to_db", fake_persist_chat_to_db)
    monkeypatch.setattr(
        "src.observability.trace_exporter.export_event_to_langfuse",
        broken_export,
    )
    monkeypatch.setenv("OBSERVABILITY_ENABLED", "true")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/chat", json={"message": "Mụn đầu đen là gì?"})

    assert response.status_code == 200
    assert response.json()["answer"] == "Câu trả lời kiểm thử."


def test_openapi_has_explicit_success_schemas_for_active_endpoints():
    schema = app.openapi()
    expected = {
        ("/models", "get"): "ModelsResponse",
        ("/chat/sessions/{session_id}/messages", "get"): None,
        ("/chat/sessions/{session_id}/rename", "patch"): "RenameResponse",
        ("/chat/sessions/{session_id}/hide", "patch"): "HideResponse",
    }

    for (path, method), model_name in expected.items():
        response_schema = schema["paths"][path][method]["responses"]["200"]["content"]["application/json"]["schema"]
        if model_name:
            assert response_schema["$ref"].endswith(f"/{model_name}")
        else:
            assert response_schema["type"] == "array"
            assert response_schema["items"]["$ref"].endswith("/MessageResponse")


@pytest.mark.asyncio
async def test_chat_prefers_client_history_and_uses_recent_db_fallback(monkeypatch):
    captured: list[list[dict[str, str]]] = []
    db_calls: list[str] = []

    async def fake_run_clinical_agent(**kwargs):
        captured.append(kwargs["conversation_history"])
        return {
            "answer": "Câu trả lời từ evidence.",
            "session_id": kwargs["session_id"],
            "sources": [],
            "vector_contexts": [],
            "is_in_domain": True,
            "retrieval_status": "ok",
            "fallback_applied": False,
            "fallback_type": "none",
            "actual_provider": "gemini",
            "actual_model": "gemini-3.5-flash-lite",
            "pipeline_manifest": {"phase": "production", "answer_cache_version": "v10"},
        }

    async def fake_load_recent_history(session_id: str, owner_user_id: str):
        db_calls.append(session_id)
        return [
            {"role": "assistant", "content": "recent assistant"},
            {"role": "user", "content": "recent user"},
        ]

    async def fake_persist_chat_to_db(**kwargs):
        return None

    monkeypatch.setattr("src.api.chat_routes.run_clinical_agent", fake_run_clinical_agent)
    monkeypatch.setattr("src.api.chat_routes._load_recent_history_from_db", fake_load_recent_history)
    monkeypatch.setattr("src.api.chat_routes._persist_chat_to_db", fake_persist_chat_to_db)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        with_client = await client.post(
            "/chat",
            json={
                "message": "Câu tiếp theo",
                "session_id": "client-history",
                "conversation_history": [{"role": "user", "content": "client wins"}],
            },
        )
        with_db = await client.post(
            "/chat",
            json={"message": "Câu tiếp theo", "session_id": "db-history"},
        )

    assert with_client.status_code == 200
    assert with_db.status_code == 200
    assert captured[0] == [{"role": "user", "content": "client wins"}]
    assert captured[1] == [
        {"role": "assistant", "content": "recent assistant"},
        {"role": "user", "content": "recent user"},
    ]
    assert db_calls == ["db-history"]
