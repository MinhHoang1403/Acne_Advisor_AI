#!/usr/bin/env python3
"""Tạo bảng chat, người dùng và phiên đăng nhập trong PostgreSQL theo cách idempotent.

Mọi statement dùng ``IF NOT EXISTS``; script không drop table hay xóa row. Đây là
schema initializer có side effect, không phải readiness check read-only.

Đoạn chat cũ (trước khi có đăng nhập) có ``owner_user_id`` NULL nên không ai xem
được. Sau khi đăng nhập lần đầu, chủ dự án có thể gán chúng cho tài khoản của mình:

    python scripts/init_chat_schema.py --assign-legacy-to email@example.com
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env", override=False)
except ImportError:
    pass

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger("init_chat_schema")

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://user:password@localhost:5433/acne_agent_db",
)

# ---------------------------------------------------------------------------
# SQL Statements
# ---------------------------------------------------------------------------

CREATE_CHAT_SESSIONS = """
CREATE TABLE IF NOT EXISTS chat_sessions (
    id              TEXT        PRIMARY KEY,
    user_id         TEXT,
    title           TEXT        NOT NULL DEFAULT 'Đoạn chat mới',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    hidden          BOOLEAN     NOT NULL DEFAULT false,
    metadata        JSONB
);
"""

CREATE_CHAT_MESSAGES = """
CREATE TABLE IF NOT EXISTS chat_messages (
    id              TEXT        PRIMARY KEY,
    session_id      TEXT        NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role            TEXT        NOT NULL CHECK (role IN ('user', 'assistant')),
    content         TEXT        NOT NULL,
    sources         JSONB,
    metadata        JSONB,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

CREATE_INDEX_MESSAGES_SESSION = """
CREATE INDEX IF NOT EXISTS idx_chat_messages_session_id
    ON chat_messages (session_id);
"""

CREATE_INDEX_MESSAGES_CREATED = """
CREATE INDEX IF NOT EXISTS idx_chat_messages_created_at
    ON chat_messages (session_id, created_at);
"""

CREATE_INDEX_SESSIONS_UPDATED = """
CREATE INDEX IF NOT EXISTS idx_chat_sessions_updated_at
    ON chat_sessions (updated_at DESC);
"""

CREATE_INDEX_SESSIONS_HIDDEN = """
CREATE INDEX IF NOT EXISTS idx_chat_sessions_hidden
    ON chat_sessions (hidden);
"""


# Người dùng; ``google_sub`` là định danh ổn định do Google cấp (tài khoản riêng để NULL, xem
# ADD_APP_USER_LOCAL_AUTH).
CREATE_APP_USERS = """
CREATE TABLE IF NOT EXISTS app_users (
    id              TEXT        PRIMARY KEY,
    google_sub      TEXT        NOT NULL UNIQUE,
    email           TEXT,
    google_name     TEXT,
    display_name    TEXT        NOT NULL,
    avatar_url      TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_login_at   TIMESTAMPTZ
);
"""

# Phiên đăng nhập phía server; ``id`` là SHA-256 của token trong cookie.
CREATE_AUTH_SESSIONS = """
CREATE TABLE IF NOT EXISTS auth_sessions (
    id              TEXT        PRIMARY KEY,
    user_id         TEXT        NOT NULL REFERENCES app_users(id) ON DELETE CASCADE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at      TIMESTAMPTZ NOT NULL
);
"""

# Khách chỉ có bộ đếm câu hỏi; nội dung chat của khách không lưu PostgreSQL.
CREATE_GUEST_VISITORS = """
CREATE TABLE IF NOT EXISTS guest_visitors (
    id              TEXT        PRIMARY KEY,
    question_count  INTEGER     NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

# Hạn mức câu hỏi khách theo IP (đã băm HMAC) mỗi ngày UTC, chống lách bằng xóa cookie.
CREATE_GUEST_IP_USAGE = """
CREATE TABLE IF NOT EXISTS guest_ip_usage (
    ip_hash         TEXT        NOT NULL,
    usage_day       TEXT        NOT NULL,
    question_count  INTEGER     NOT NULL DEFAULT 0,
    PRIMARY KEY (ip_hash, usage_day)
);
"""

ADD_CHAT_SESSION_OWNER = """
ALTER TABLE chat_sessions
    ADD COLUMN IF NOT EXISTS owner_user_id TEXT REFERENCES app_users(id) ON DELETE CASCADE;
"""

CREATE_INDEX_SESSIONS_OWNER = """
CREATE INDEX IF NOT EXISTS idx_chat_sessions_owner_updated
    ON chat_sessions (owner_user_id, updated_at DESC);
"""

CREATE_INDEX_AUTH_SESSIONS_USER = """
CREATE INDEX IF NOT EXISTS idx_auth_sessions_user_id
    ON auth_sessions (user_id);
"""

# Hồ sơ tự khai của người dùng; chỉ hiển thị/sửa trong phần cài đặt, không đưa vào agent.
# Ngày sinh lưu dạng chuỗi ISO ``YYYY-MM-DD`` đã được API kiểm tra.
ADD_APP_USER_PROFILE_FIELDS = """
ALTER TABLE app_users
    ADD COLUMN IF NOT EXISTS birth_date TEXT,
    ADD COLUMN IF NOT EXISTS gender     TEXT,
    ADD COLUMN IF NOT EXISTS skin_type  TEXT,
    ADD COLUMN IF NOT EXISTS interests  TEXT,
    ADD COLUMN IF NOT EXISTS bio        TEXT;
"""

# Vai trò tài khoản: 'user' hoặc 'admin' (admin phụ). Admin chính không lưu ở đây mà
# xác định bằng ADMIN_OWNER_EMAIL nên không thể bị hạ quyền hay xóa qua giao diện.
ADD_APP_USER_ROLE = """
ALTER TABLE app_users
    ADD COLUMN IF NOT EXISTS role TEXT NOT NULL DEFAULT 'user';
"""

# Tài khoản riêng (tên đăng nhập + mật khẩu) dùng chung bảng app_users với tài khoản Google.
# google_sub thôi bắt buộc; ràng buộc ck_app_users_identity bảo đảm mỗi loại có đủ định danh.
# Mật khẩu, mã khôi phục và mã đặt lại do admin cấp chỉ lưu dạng băm Argon2id.
ALLOW_NON_GOOGLE_USERS = """
ALTER TABLE app_users ALTER COLUMN google_sub DROP NOT NULL;
"""

ADD_APP_USER_LOCAL_AUTH = """
ALTER TABLE app_users
    ADD COLUMN IF NOT EXISTS auth_provider          TEXT        NOT NULL DEFAULT 'google',
    ADD COLUMN IF NOT EXISTS username               TEXT,
    ADD COLUMN IF NOT EXISTS username_canonical     TEXT,
    ADD COLUMN IF NOT EXISTS password_hash          TEXT,
    ADD COLUMN IF NOT EXISTS password_disabled      BOOLEAN     NOT NULL DEFAULT false,
    ADD COLUMN IF NOT EXISTS recovery_code_hash     TEXT,
    ADD COLUMN IF NOT EXISTS admin_reset_code_hash  TEXT,
    ADD COLUMN IF NOT EXISTS admin_reset_expires_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS admin_reset_issued_by  TEXT,
    ADD COLUMN IF NOT EXISTS security_notice        TEXT;
"""

CREATE_INDEX_USERNAME = """
CREATE UNIQUE INDEX IF NOT EXISTS uq_app_users_username_canonical
    ON app_users (username_canonical);
"""

# PostgreSQL không có ADD CONSTRAINT IF NOT EXISTS nên kiểm tra pg_constraint trước.
ADD_APP_USER_IDENTITY_CHECK = """
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'ck_app_users_identity') THEN
        ALTER TABLE app_users ADD CONSTRAINT ck_app_users_identity CHECK (
            (auth_provider = 'google' AND google_sub IS NOT NULL)
            OR (auth_provider = 'local' AND username_canonical IS NOT NULL AND password_hash IS NOT NULL)
        );
    END IF;
END $$;
"""

# Đếm thử sai theo tài khoản (khóa = HMAC tên đăng nhập, kể cả tên chưa tồn tại) để giới
# hạn đoán mật khẩu/mã khôi phục theo NIST SP 800-63B-4 §3.2.2.
CREATE_LOGIN_THROTTLE = """
CREATE TABLE IF NOT EXISTS login_throttle (
    key_hash        TEXT        NOT NULL,
    purpose         TEXT        NOT NULL,
    failures        INTEGER     NOT NULL DEFAULT 0,
    blocked_until   TIMESTAMPTZ,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (key_hash, purpose)
);
"""

# Số tài khoản riêng tạo mỗi IP (băm HMAC) mỗi ngày UTC, chống đăng ký hàng loạt.
CREATE_SIGNUP_IP_USAGE = """
CREATE TABLE IF NOT EXISTS signup_ip_usage (
    ip_hash         TEXT        NOT NULL,
    usage_day       TEXT        NOT NULL,
    signup_count    INTEGER     NOT NULL DEFAULT 0,
    PRIMARY KEY (ip_hash, usage_day)
);
"""

# Chỉ gán cho tài khoản Google: email của tài khoản riêng là tự khai, chưa xác minh.
ASSIGN_LEGACY_SESSIONS = """
UPDATE chat_sessions
SET owner_user_id = (
    SELECT id FROM app_users WHERE auth_provider = 'google' AND lower(email) = lower(:email)
)
WHERE owner_user_id IS NULL
  AND EXISTS (SELECT 1 FROM app_users WHERE auth_provider = 'google' AND lower(email) = lower(:email))
"""


# Phản hồi 👍/👎 của tài khoản đăng nhập; xóa câu trả lời hoặc tài khoản thì xóa theo.
CREATE_ANSWER_FEEDBACK = """
CREATE TABLE IF NOT EXISTS answer_feedback (
    message_id      TEXT        NOT NULL REFERENCES chat_messages(id) ON DELETE CASCADE,
    user_id         TEXT        NOT NULL REFERENCES app_users(id) ON DELETE CASCADE,
    request_id      TEXT        NOT NULL,
    rating          SMALLINT    NOT NULL CHECK (rating IN (-1, 1)),
    comment         TEXT        CHECK (comment IS NULL OR char_length(comment) <= 500),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (message_id, user_id)
);
"""

CREATE_INDEX_FEEDBACK_RATING = """
CREATE INDEX IF NOT EXISTS idx_answer_feedback_rating_updated
    ON answer_feedback (rating, updated_at DESC);
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--assign-legacy-to",
        metavar="EMAIL",
        help="Gán các đoạn chat chưa có chủ cho tài khoản Google đã đăng nhập với email này.",
    )
    return parser.parse_args(argv)


async def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger.info("=" * 60)
    logger.info("Chat History Schema Initialisation")
    logger.info("=" * 60)

    try:
        from sqlalchemy import text
        from sqlalchemy.ext.asyncio import create_async_engine
    except ImportError as exc:
        logger.error("Missing dependency: %s", exc)
        raise SystemExit(
            "Run: pip install sqlalchemy[asyncio] asyncpg"
        ) from exc

    engine = create_async_engine(DATABASE_URL, echo=(LOG_LEVEL == "DEBUG"))

    try:
        async with engine.begin() as conn:
            logger.info("Creating table chat_sessions (IF NOT EXISTS)...")
            await conn.execute(text(CREATE_CHAT_SESSIONS))
            logger.info("✓ chat_sessions ready.")

            logger.info("Creating table chat_messages (IF NOT EXISTS)...")
            await conn.execute(text(CREATE_CHAT_MESSAGES))
            logger.info("✓ chat_messages ready.")

            logger.info("Creating indexes...")
            await conn.execute(text(CREATE_INDEX_MESSAGES_SESSION))
            await conn.execute(text(CREATE_INDEX_MESSAGES_CREATED))
            await conn.execute(text(CREATE_INDEX_SESSIONS_UPDATED))
            await conn.execute(text(CREATE_INDEX_SESSIONS_HIDDEN))
            logger.info("✓ Indexes ready.")

            logger.info("Creating auth tables (IF NOT EXISTS)...")
            await conn.execute(text(CREATE_APP_USERS))
            await conn.execute(text(ADD_APP_USER_PROFILE_FIELDS))
            await conn.execute(text(ADD_APP_USER_ROLE))
            await conn.execute(text(ALLOW_NON_GOOGLE_USERS))
            await conn.execute(text(ADD_APP_USER_LOCAL_AUTH))
            await conn.execute(text(CREATE_INDEX_USERNAME))
            await conn.execute(text(ADD_APP_USER_IDENTITY_CHECK))
            await conn.execute(text(CREATE_LOGIN_THROTTLE))
            await conn.execute(text(CREATE_SIGNUP_IP_USAGE))
            await conn.execute(text(CREATE_AUTH_SESSIONS))
            await conn.execute(text(CREATE_GUEST_VISITORS))
            await conn.execute(text(CREATE_GUEST_IP_USAGE))
            await conn.execute(text(ADD_CHAT_SESSION_OWNER))
            await conn.execute(text(CREATE_INDEX_SESSIONS_OWNER))
            await conn.execute(text(CREATE_INDEX_AUTH_SESSIONS_USER))
            logger.info("✓ Auth tables and chat ownership column ready.")

            await conn.execute(text(CREATE_ANSWER_FEEDBACK))
            await conn.execute(text(CREATE_INDEX_FEEDBACK_RATING))
            logger.info("✓ answer_feedback ready.")

            if args.assign_legacy_to:
                result = await conn.execute(
                    text(ASSIGN_LEGACY_SESSIONS), {"email": args.assign_legacy_to.strip()}
                )
                logger.info("✓ Assigned %d legacy chat sessions.", result.rowcount or 0)

        logger.info("=" * 60)
        logger.info("✅ Chat history schema initialisation completed successfully.")
        logger.info("=" * 60)
        return 0

    except Exception as exc:
        logger.error("Chat schema initialisation failed: %s", exc, exc_info=True)
        return 1

    finally:
        await engine.dispose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
