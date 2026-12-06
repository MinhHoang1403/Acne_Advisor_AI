"""Repository cho người dùng, phiên đăng nhập và bộ đếm câu hỏi của khách.

Caller cấp ``AsyncSession`` và sở hữu transaction. Mọi thời điểm được bind từ
Python (UTC) để so sánh nhất quán; bộ đếm khách tăng bằng một câu lệnh có điều kiện
nên các request song song không vượt được hạn mức.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

# Các trường hồ sơ người dùng được phép tự sửa (danh sách trắng cho câu UPDATE).
PROFILE_FIELDS = ("display_name", "birth_date", "gender", "skin_type", "interests", "bio")
USER_COLUMNS = "id, email, google_name, avatar_url, role, " + ", ".join(PROFILE_FIELDS)
ASSIGNABLE_ROLES = frozenset({"user", "admin"})
DISPLAY_NAME_MAX_CHARS = 60


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _clip(value: Any, limit: int) -> Optional[str]:
    if value is None:
        return None
    text_value = str(value).strip()
    return text_value[:limit] or None


async def upsert_google_user(session: AsyncSession, claims: dict[str, Any]) -> dict:
    """Tạo/cập nhật user theo ``sub``; giữ nguyên tên hiển thị người dùng đã tự đặt."""

    now = utc_now()
    google_name = _clip(claims.get("name"), 120)
    email = _clip(claims.get("email"), 320)
    fallback_name = (google_name or (email.split("@")[0] if email else None) or "Người dùng")
    result = await session.execute(
        text(f"""
            INSERT INTO app_users
                (id, google_sub, email, google_name, display_name, avatar_url,
                 created_at, updated_at, last_login_at)
            VALUES
                (:id, :sub, :email, :google_name, :display_name, :avatar_url, :now, :now, :now)
            ON CONFLICT (google_sub) DO UPDATE SET
                email = EXCLUDED.email,
                google_name = EXCLUDED.google_name,
                avatar_url = EXCLUDED.avatar_url,
                updated_at = EXCLUDED.updated_at,
                last_login_at = EXCLUDED.last_login_at
            RETURNING {USER_COLUMNS}
        """),
        {
            "id": str(uuid.uuid4()),
            "sub": str(claims["sub"])[:255],
            "email": email,
            "google_name": google_name,
            "display_name": fallback_name[:DISPLAY_NAME_MAX_CHARS],
            "avatar_url": _clip(claims.get("picture"), 1000),
            "now": now,
        },
    )
    return dict(result.mappings().one())


async def update_profile(session: AsyncSession, user_id: str, changes: dict[str, Any]) -> Optional[dict]:
    """Cập nhật một phần hồ sơ; chỉ nhận cột trong ``PROFILE_FIELDS`` nên không thể ghi cột khác."""

    columns = [name for name in PROFILE_FIELDS if name in changes]
    assignments = "".join(f"{name} = :{name}, " for name in columns)
    result = await session.execute(
        text(f"""
            UPDATE app_users SET {assignments}updated_at = :now
            WHERE id = :id
            RETURNING {USER_COLUMNS}
        """),
        {**{name: changes[name] for name in columns}, "id": user_id, "now": utc_now()},
    )
    row = result.mappings().fetchone()
    return dict(row) if row else None


async def create_auth_session(session: AsyncSession, *, token_hash: str, user_id: str, ttl_seconds: int) -> None:
    now = utc_now()
    # Dọn các phiên đã hết hạn của chính user này để bảng không phình vô hạn.
    await session.execute(
        text("DELETE FROM auth_sessions WHERE user_id = :user_id AND expires_at <= :now"),
        {"user_id": user_id, "now": now},
    )
    await session.execute(
        text("""
            INSERT INTO auth_sessions (id, user_id, created_at, expires_at)
            VALUES (:id, :user_id, :now, :expires_at)
        """),
        {"id": token_hash, "user_id": user_id, "now": now, "expires_at": now + timedelta(seconds=ttl_seconds)},
    )


async def get_user_by_session(session: AsyncSession, token_hash: str) -> Optional[dict]:
    result = await session.execute(
        text(f"""
            SELECT {", ".join(f"u.{name}" for name in USER_COLUMNS.split(", "))}
            FROM auth_sessions s JOIN app_users u ON u.id = s.user_id
            WHERE s.id = :id AND s.expires_at > :now
        """),
        {"id": token_hash, "now": utc_now()},
    )
    row = result.mappings().fetchone()
    return dict(row) if row else None


async def delete_auth_session(session: AsyncSession, token_hash: str) -> None:
    await session.execute(text("DELETE FROM auth_sessions WHERE id = :id"), {"id": token_hash})


async def list_users(session: AsyncSession) -> list[dict]:
    """Danh sách tài khoản cho trang quản trị, kèm số đoạn chat; mới đăng nhập gần nhất trước."""

    result = await session.execute(
        text("""
            SELECT u.id, u.email, u.display_name, u.avatar_url, u.role, u.created_at, u.last_login_at,
                   (SELECT count(*) FROM chat_sessions s WHERE s.owner_user_id = u.id) AS chat_count
            FROM app_users u
            ORDER BY u.last_login_at DESC, u.created_at DESC
        """)
    )
    return [dict(row) for row in result.mappings().all()]


async def get_user(session: AsyncSession, user_id: str) -> Optional[dict]:
    result = await session.execute(
        text(f"SELECT {USER_COLUMNS} FROM app_users WHERE id = :id"), {"id": user_id}
    )
    row = result.mappings().fetchone()
    return dict(row) if row else None


async def set_user_role(session: AsyncSession, user_id: str, role: str) -> None:
    if role not in ASSIGNABLE_ROLES:
        raise ValueError(f"Unsupported role: {role}")
    await session.execute(
        text("UPDATE app_users SET role = :role, updated_at = :now WHERE id = :id"),
        {"role": role, "id": user_id, "now": utc_now()},
    )


async def delete_user(session: AsyncSession, user_id: str) -> None:
    """Xóa tài khoản cùng mọi đoạn chat, tin nhắn và phiên đăng nhập của nó.

    Xóa tường minh từng bảng thay vì chỉ dựa vào ``ON DELETE CASCADE`` để kết quả như
    nhau trên PostgreSQL và SQLite (test). Phiên đăng nhập bị xóa nên cookie cũ mất
    hiệu lực ngay: người dùng phải đăng nhập lại và bắt đầu chat mới.
    """

    params = {"id": user_id}
    await session.execute(
        text("""
            DELETE FROM chat_messages
            WHERE session_id IN (SELECT id FROM chat_sessions WHERE owner_user_id = :id)
        """),
        params,
    )
    await session.execute(text("DELETE FROM chat_sessions WHERE owner_user_id = :id"), params)
    await session.execute(text("DELETE FROM auth_sessions WHERE user_id = :id"), params)
    await session.execute(text("DELETE FROM app_users WHERE id = :id"), params)


async def create_guest(session: AsyncSession, guest_hash: str) -> None:
    now = utc_now()
    await session.execute(
        text("""
            INSERT INTO guest_visitors (id, question_count, created_at, updated_at)
            VALUES (:id, 0, :now, :now)
            ON CONFLICT (id) DO NOTHING
        """),
        {"id": guest_hash, "now": now},
    )


async def get_guest_question_count(session: AsyncSession, guest_hash: str) -> Optional[int]:
    result = await session.execute(
        text("SELECT question_count FROM guest_visitors WHERE id = :id"), {"id": guest_hash}
    )
    row = result.fetchone()
    return int(row[0]) if row else None


async def reserve_guest_question(session: AsyncSession, guest_hash: str, limit: int) -> Optional[int]:
    """Tăng bộ đếm nếu còn lượt; trả số câu đã dùng hoặc ``None`` khi hết lượt."""

    result = await session.execute(
        text("""
            UPDATE guest_visitors
            SET question_count = question_count + 1, updated_at = :now
            WHERE id = :id AND question_count < :limit
            RETURNING question_count
        """),
        {"id": guest_hash, "limit": limit, "now": utc_now()},
    )
    row = result.fetchone()
    return int(row[0]) if row else None


async def release_guest_question(session: AsyncSession, guest_hash: str) -> None:
    await session.execute(
        text("""
            UPDATE guest_visitors SET question_count = question_count - 1
            WHERE id = :id AND question_count > 0
        """),
        {"id": guest_hash},
    )


async def reserve_ip_question(session: AsyncSession, ip_hash: str, usage_day: str, limit: int) -> bool:
    """Tăng hạn mức theo IP trong ngày; trả ``False`` khi IP đã dùng hết."""

    result = await session.execute(
        text("""
            INSERT INTO guest_ip_usage (ip_hash, usage_day, question_count)
            VALUES (:ip_hash, :usage_day, 1)
            ON CONFLICT (ip_hash, usage_day) DO UPDATE
                SET question_count = guest_ip_usage.question_count + 1
                WHERE guest_ip_usage.question_count < :limit
            RETURNING question_count
        """),
        {"ip_hash": ip_hash, "usage_day": usage_day, "limit": limit},
    )
    return result.fetchone() is not None


async def release_ip_question(session: AsyncSession, ip_hash: str, usage_day: str) -> None:
    await session.execute(
        text("""
            UPDATE guest_ip_usage SET question_count = question_count - 1
            WHERE ip_hash = :ip_hash AND usage_day = :usage_day AND question_count > 0
        """),
        {"ip_hash": ip_hash, "usage_day": usage_day},
    )
