"""
tests/conftest.py – Shared pytest fixtures
==========================================
"""

from __future__ import annotations

import os

import pytest

# Force test environment
os.environ.setdefault("APP_ENV", "development")
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://user:password@localhost:5433/acne_agent_db")
os.environ["RERANKER_ENABLED"] = "false"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


@pytest.fixture(scope="session")
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def _reset_process_query_embedding_cache():
    from src.database.vector_store import clear_query_embedding_cache

    clear_query_embedding_cache()
    yield
    clear_query_embedding_cache()


@pytest.fixture(autouse=True)
def _isolate_shared_google_genai_clients(monkeypatch):
    """Mỗi test có cache client Google riêng để client giả không rò sang test khác."""

    import weakref

    from src.integrations import google_genai

    monkeypatch.setattr(google_genai, "_SHARED_SYNC_CLIENTS", {})
    monkeypatch.setattr(google_genai, "_SHARED_ASYNC_CLIENTS", weakref.WeakKeyDictionary())
    yield


# --- Xác thực ---------------------------------------------------------------------
# Test chat/RAG không kiểm xác thực nên mặc định chạy dưới một tài khoản giả lập và
# bỏ qua CSRF. Test xác thực/phân quyền khai báo fixture ``real_auth`` để dùng
# dependency thật.

TEST_USER = {
    "id": "test-user",
    "email": "tester@example.com",
    "google_name": "Tester",
    "display_name": "Tester",
    "avatar_url": None,
}


@pytest.fixture
def real_auth():
    """Đánh dấu test cần dependency xác thực thật (không ghi đè)."""
    return True


@pytest.fixture(autouse=True)
def _override_auth_dependencies(request):
    from src.api.app import app
    from src.auth.identity import Principal, get_chat_principal, require_user, verify_csrf

    if "real_auth" in request.fixturenames:
        yield
        return

    principal = Principal(kind="user", user=dict(TEST_USER))

    async def _principal():
        return principal

    async def _no_csrf():
        return None

    app.dependency_overrides[get_chat_principal] = _principal
    app.dependency_overrides[require_user] = _principal
    app.dependency_overrides[verify_csrf] = _no_csrf
    try:
        yield
    finally:
        for dependency in (get_chat_principal, require_user, verify_csrf):
            app.dependency_overrides.pop(dependency, None)
