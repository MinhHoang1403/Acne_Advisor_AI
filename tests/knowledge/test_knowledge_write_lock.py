"""Khóa ghi kho bằng PostgreSQL advisory lock: loại trừ lẫn nhau và tự nhả khi đóng kết nối."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager

import pytest

from scripts import knowledge_build
from src.database import locks


def _database_url() -> str:
    from src.database.connection import DATABASE_URL

    return os.getenv("KNOWLEDGE_LOCK_TEST_DATABASE_URL", DATABASE_URL)


async def _postgres_available(url: str) -> bool:
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlalchemy.pool import NullPool

    engine = create_async_engine(url, poolclass=NullPool)
    try:
        async with engine.connect() as connection:
            await asyncio.wait_for(connection.execute(text("SELECT 1")), timeout=3)
        return True
    except Exception:
        return False
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_second_holder_is_rejected_and_lock_is_released_after_exit():
    url = _database_url()
    if not url.startswith("postgresql") or not await _postgres_available(url):
        pytest.skip("Cần PostgreSQL thật (Docker local) để kiểm tra advisory lock")

    async with locks.knowledge_write_lock(url):
        with pytest.raises(locks.KnowledgeLockBusy):
            async with locks.knowledge_write_lock(url):
                pass
    # Kết nối giữ khóa đã đóng nên lấy lại được ngay.
    async with locks.knowledge_write_lock(url):
        pass


@pytest.mark.asyncio
async def test_cli_build_refuses_to_run_while_another_writer_holds_the_lock(monkeypatch, capsys):
    calls = []

    @asynccontextmanager
    async def busy_lock():
        raise locks.KnowledgeLockBusy()
        yield  # pragma: no cover

    async def build_knowledge(**kwargs):
        calls.append(kwargs)
        return {"passed": True}

    monkeypatch.setattr(knowledge_build, "knowledge_write_lock", busy_lock)
    monkeypatch.setattr(knowledge_build, "build_knowledge", build_knowledge)

    assert await knowledge_build.async_main(["build"]) == 3
    assert calls == []
    assert locks.BUSY_MESSAGE in capsys.readouterr().err


@pytest.mark.asyncio
async def test_cli_read_only_commands_do_not_take_the_lock(monkeypatch):
    @asynccontextmanager
    async def forbidden_lock():
        raise AssertionError("status không được lấy khóa ghi kho")
        yield  # pragma: no cover

    async def knowledge_status():
        return {"passed": True}

    monkeypatch.setattr(knowledge_build, "knowledge_write_lock", forbidden_lock)
    monkeypatch.setattr(knowledge_build, "knowledge_status", knowledge_status)

    assert await knowledge_build.async_main(["status"]) == 0
