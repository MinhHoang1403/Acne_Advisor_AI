"""Khởi tạo SQLAlchemy engine và factory cho PostgreSQL sessions.

Connection URL đến từ ``DATABASE_URL``. Long-running API dùng connection pool;
test/script có thể bật ``DB_USE_NULL_POOL``. Module không chứa query nghiệp vụ;
query chat và transaction ownership nằm trong repositories/API callers.
"""

from __future__ import annotations

import os
from pathlib import Path
try:
    from dotenv import load_dotenv

    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    load_dotenv(PROJECT_ROOT / ".env", override=False)
except ImportError:
    pass

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

DATABASE_URL: str = os.environ.get(
    "DATABASE_URL",
    "postgresql+asyncpg://user:password@localhost:5433/acne_agent_db",
)

# ---------------------------------------------------------------------------
# NullPool dành cho process ngắn/test; service dài hạn tái sử dụng connection pool.
# ---------------------------------------------------------------------------
_use_null_pool = os.getenv("DB_USE_NULL_POOL", "false").lower() == "true"

_pool_options = (
    {"poolclass": NullPool}
    if _use_null_pool
    else {
        "pool_size": int(os.getenv("DB_POOL_SIZE", "10")),
        "max_overflow": int(os.getenv("DB_MAX_OVERFLOW", "20")),
        "pool_timeout": int(os.getenv("DB_POOL_TIMEOUT", "30")),
        # Kiểm tra kết nối còn sống mỗi lần lấy ra khỏi pool ("pessimistic disconnect
        # handling") và đóng kết nối cũ hơn ``pool_recycle`` giây, để kết nối bị
        # PostgreSQL/Docker cắt khi rảnh không làm lỗi request đầu tiên sau đó.
        # Giá trị 3600 theo ví dụ của tài liệu SQLAlchemy 2.0, mục "Dealing with
        # Disconnects": https://docs.sqlalchemy.org/en/20/core/pooling.html#dealing-with-disconnects
        "pool_pre_ping": True,
        "pool_recycle": int(os.getenv("DB_POOL_RECYCLE", "3600")),
    }
)
engine = create_async_engine(
    DATABASE_URL,
    echo=os.getenv("LOG_LEVEL", "INFO").upper() == "DEBUG",
    **_pool_options,
)

# ---------------------------------------------------------------------------
# Session không expire object sau commit để API vẫn đọc được dữ liệu đã ghi.
# ---------------------------------------------------------------------------
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
    autocommit=False,
)
