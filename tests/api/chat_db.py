"""Schema SQLite dùng trong test, mô phỏng các bảng PostgreSQL của chat và xác thực."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

TEST_SCHEMA = (
    "CREATE TABLE chat_sessions (id TEXT PRIMARY KEY, user_id TEXT, owner_user_id TEXT, title TEXT, "
    "hidden BOOLEAN DEFAULT 0, metadata TEXT, created_at TEXT, updated_at TEXT)",
    "CREATE TABLE chat_messages (id TEXT PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, "
    "sources TEXT, metadata TEXT, created_at TIMESTAMP)",
    "CREATE TABLE app_users (id TEXT PRIMARY KEY, google_sub TEXT UNIQUE, email TEXT, "
    "google_name TEXT, display_name TEXT NOT NULL, avatar_url TEXT, created_at TEXT, updated_at TEXT, "
    "last_login_at TEXT, birth_date TEXT, gender TEXT, skin_type TEXT, interests TEXT, bio TEXT, "
    "role TEXT NOT NULL DEFAULT 'user', auth_provider TEXT NOT NULL DEFAULT 'google', username TEXT, "
    "username_canonical TEXT UNIQUE, password_hash TEXT, password_disabled BOOLEAN NOT NULL DEFAULT 0, "
    "recovery_code_hash TEXT, admin_reset_code_hash TEXT, admin_reset_expires_at TEXT, "
    "admin_reset_issued_by TEXT, security_notice TEXT, "
    "CHECK ((auth_provider = 'google' AND google_sub IS NOT NULL) OR (auth_provider = 'local' "
    "AND username_canonical IS NOT NULL AND password_hash IS NOT NULL)))",
    "CREATE TABLE auth_sessions (id TEXT PRIMARY KEY, user_id TEXT NOT NULL, created_at TEXT, "
    "expires_at TEXT NOT NULL)",
    "CREATE TABLE guest_visitors (id TEXT PRIMARY KEY, question_count INTEGER NOT NULL DEFAULT 0, "
    "created_at TEXT, updated_at TEXT)",
    "CREATE TABLE guest_ip_usage (ip_hash TEXT NOT NULL, usage_day TEXT NOT NULL, "
    "question_count INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (ip_hash, usage_day))",
    "CREATE TABLE login_throttle (key_hash TEXT NOT NULL, purpose TEXT NOT NULL, "
    "failures INTEGER NOT NULL DEFAULT 0, blocked_until TEXT, updated_at TEXT, PRIMARY KEY (key_hash, purpose))",
    "CREATE TABLE signup_ip_usage (ip_hash TEXT NOT NULL, usage_day TEXT NOT NULL, "
    "signup_count INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (ip_hash, usage_day))",
    "CREATE TABLE answer_feedback (message_id TEXT NOT NULL REFERENCES chat_messages(id) ON DELETE CASCADE, "
    "user_id TEXT NOT NULL, request_id TEXT NOT NULL, "
    "rating INTEGER NOT NULL CHECK (rating IN (-1, 1)), comment TEXT, created_at TEXT DEFAULT (now()), "
    "updated_at TEXT DEFAULT (now()), PRIMARY KEY (message_id, user_id))",
)


async def create_test_database(path: str) -> tuple[AsyncEngine, async_sessionmaker]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{path}")

    @event.listens_for(engine.sync_engine, "connect")
    def setup(connection, _record):
        connection.create_function("now", 0, lambda: datetime.now(timezone.utc).isoformat())
        # Bật khóa ngoại để mô phỏng ON DELETE CASCADE của answer_feedback như PostgreSQL.
        connection.execute("PRAGMA foreign_keys = ON")

    async with engine.begin() as connection:
        for statement in TEST_SCHEMA:
            await connection.execute(text(statement))
    return engine, async_sessionmaker(engine, expire_on_commit=False)
