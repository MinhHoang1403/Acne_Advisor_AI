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
