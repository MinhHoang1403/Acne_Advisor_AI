"""Khóa loại trừ lẫn nhau cho các tác vụ ghi kho tri thức bằng PostgreSQL advisory lock.

Hai đường ghi kho (job của trang quản trị và CLI ``scripts/knowledge_build.py``) cùng
ghi Qdrant/Neo4j và chuyển alias. Chạy song song sẽ làm kho lệch giữa hai nơi, nên mỗi
đường phải giữ khóa này suốt thời gian build và kích hoạt.

Khóa cấp phiên (session-level) gắn với một kết nối riêng: tiến trình chết thì kết nối
đóng và PostgreSQL tự nhả khóa, không bao giờ kẹt. Tài liệu: PostgreSQL "Advisory Locks"
và hàm ``pg_try_advisory_lock`` (https://www.postgresql.org/docs/current/explicit-locking.html#ADVISORY-LOCKS).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Optional

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

# Định danh khóa trong không gian advisory lock của database này. Giá trị tùy chọn, chỉ cần
# không trùng khóa advisory nào khác trong cùng database (dự án không dùng khóa nào khác).
KNOWLEDGE_WRITE_LOCK_KEY = 7_311_052_026

BUSY_MESSAGE = "Đang có tác vụ cập nhật kho khác, hãy chờ tác vụ đó xong rồi thử lại."


class KnowledgeLockBusy(RuntimeError):
    """Tiến trình khác đang giữ khóa ghi kho."""

    def __init__(self) -> None:
        super().__init__(BUSY_MESSAGE)


@asynccontextmanager
async def knowledge_write_lock(database_url: Optional[str] = None) -> AsyncIterator[None]:
    """Giữ khóa ghi kho trong suốt khối ``async with``; khóa đang bận thì báo ngay, không chờ."""

    if database_url is None:
        from src.database.connection import DATABASE_URL

        database_url = DATABASE_URL
    # NullPool: kết nối thật sự đóng khi ra khỏi khối, nên khóa chắc chắn được nhả.
    engine = create_async_engine(database_url, poolclass=NullPool)
    try:
        # AUTOCOMMIT để kết nối không giữ một transaction mở suốt quá trình build dài.
        async with engine.connect() as connection:
            connection = await connection.execution_options(isolation_level="AUTOCOMMIT")
            acquired = (
                await connection.execute(
                    text("SELECT pg_try_advisory_lock(:key)"), {"key": KNOWLEDGE_WRITE_LOCK_KEY}
                )
            ).scalar()
            if not acquired:
                raise KnowledgeLockBusy()
            try:
                yield
            finally:
                await connection.execute(
                    text("SELECT pg_advisory_unlock(:key)"), {"key": KNOWLEDGE_WRITE_LOCK_KEY}
                )
    finally:
        await engine.dispose()
