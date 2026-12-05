"""Repository lưu chat session/message trong PostgreSQL.

Caller cấp ``AsyncSession`` và sở hữu transaction boundary. Raw SQL được bind
parameter; message ID làm idempotency key qua ``ON CONFLICT DO NOTHING``. Hide
chỉ đặt cờ, còn delete là operation tách biệt.

Phân quyền: mọi hàm đọc/sửa theo phiên đều bắt buộc ``owner_user_id`` và lọc
``chat_sessions.owner_user_id`` ngay trong câu SQL, nên một tài khoản không thể đọc
hay thao tác đoạn chat của tài khoản khác dù biết ``session_id``. Metadata đi qua allow-by-
exclusion sanitizer để tránh lưu credential/raw error phổ biến.
"""

from __future__ import annotations

import logging
import uuid
import json
from datetime import datetime, timezone
from typing import Any, Optional, cast

from sqlalchemy import CursorResult, text
from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)


async def create_or_update_session(
    session: AsyncSession,
    session_id: str,
    title: str,
    owner_user_id: str,
    hidden: bool = False,
    metadata: Optional[dict] = None,
) -> dict:
    """UPSERT chat session của ``owner_user_id`` và cập nhật ``updated_at``.

    Khi ``session_id`` đã tồn tại nhưng thuộc người khác, điều kiện ``WHERE`` của
    ``DO UPDATE`` không khớp nên không có dòng nào trả về (``{}``); caller phải coi
    đó là truy cập bị từ chối. Title hiện có không bị ghi đè tại đây.
    """
    result = await session.execute(
        text("""
            INSERT INTO chat_sessions
                (id, owner_user_id, title, hidden, metadata, created_at, updated_at)
            VALUES (:id, :owner_user_id, :title, :hidden, :metadata, now(), now())
            ON CONFLICT (id) DO UPDATE SET updated_at = now()
                WHERE chat_sessions.owner_user_id = EXCLUDED.owner_user_id
            RETURNING id, owner_user_id, title, created_at, updated_at, hidden
        """),
        {
            "id": session_id,
            "owner_user_id": owner_user_id,
            "title": title,
            "hidden": hidden,
            "metadata": json.dumps(metadata, ensure_ascii=False) if metadata else None,
        },
    )
    row = result.mappings().fetchone()
    return dict(row) if row else {}


async def get_session_owner(session: AsyncSession, session_id: str) -> tuple[bool, Optional[str]]:
    """Trả ``(tồn_tại, owner_user_id)`` để API chặn ghi vào phiên của người khác."""
    result = await session.execute(
        text("SELECT owner_user_id FROM chat_sessions WHERE id = :id"),
        {"id": session_id},
    )
    row = result.fetchone()
    return (row is not None, row[0] if row else None)

async def save_message(
    session: AsyncSession,
    session_id: str,
    role: str,
    content: str,
    message_id: Optional[str] = None,
    sources: Optional[list] = None,
    metadata: Optional[dict] = None,
    created_at: Optional[datetime] = None,
) -> dict:
    """Ghi chat message theo idempotency key là primary key ``message_id``.

    ``ON CONFLICT DO NOTHING`` ngăn tạo bản sao khi client gửi lại cùng message
    do retry hoặc refresh.
    """
    if message_id is None:
        message_id = str(uuid.uuid4())

    # Metadata được lọc trước khi JSON serialization; message content giữ nguyên.
    safe_metadata = _sanitize_metadata(metadata) if metadata else None

    ts = created_at or datetime.now(timezone.utc)

    result = await session.execute(
        text("""
            INSERT INTO chat_messages
                (id, session_id, role, content, sources, metadata, created_at)
            VALUES
                (:id, :session_id, :role, :content, :sources, :metadata, :created_at)
            ON CONFLICT (id) DO NOTHING
            RETURNING id, session_id, role, content, created_at
        """),
        {
            "id": message_id,
            "session_id": session_id,
            "role": role,
            "content": content,
            "sources": _json_or_none(sources),
            "metadata": _json_or_none(safe_metadata),
            "created_at": ts,
        },
    )
    row = result.mappings().fetchone()
    return dict(row) if row else {"id": message_id, "duplicate": True}


async def get_sessions(
    session: AsyncSession,
    owner_user_id: str,
    include_hidden: bool = False,
) -> list[dict]:
    """Đọc chat sessions của một người dùng theo ``updated_at`` giảm dần."""
    hidden_clause = "" if include_hidden else "AND hidden = false"
    result = await session.execute(
        text(f"""
            SELECT id, title, created_at, updated_at, hidden
            FROM chat_sessions
            WHERE owner_user_id = :owner_user_id {hidden_clause}
            ORDER BY updated_at DESC
        """),
        {"owner_user_id": owner_user_id},
    )
    return [dict(row) for row in result.mappings().fetchall()]

async def get_messages(
    session: AsyncSession,
    session_id: str,
    owner_user_id: str,
    limit: int = 50,
    offset: int = 0,
) -> Optional[list[dict]]:
    """Đọc messages theo ``created_at`` tăng dần; ``None`` khi phiên không thuộc owner."""
    exists, owner = await get_session_owner(session, session_id)
    if not exists or owner != owner_user_id:
        return None
    result = await session.execute(
        text("""
            SELECT m.id, m.session_id, m.role, m.content, m.sources, m.metadata, m.created_at
            FROM chat_messages m
            JOIN chat_sessions s ON s.id = m.session_id
            WHERE m.session_id = :session_id AND s.owner_user_id = :owner_user_id
            ORDER BY m.created_at ASC, m.id ASC
            LIMIT :limit
            OFFSET :offset
        """),
        {"session_id": session_id, "owner_user_id": owner_user_id, "limit": limit, "offset": offset},
    )
    return [dict(row) for row in result.mappings().fetchall()]

async def get_request_messages(session: AsyncSession, request_id: str) -> list[dict]:
    """Read the two immutable message identities for one logical request.

    Kết quả kèm ``owner_user_id`` của phiên để API từ chối phát lại lượt chat của
    tài khoản khác.
    """
    identity = uuid.UUID(request_id)
    result = await session.execute(
        text("SELECT m.id, m.session_id, m.role, m.content, m.sources, m.metadata, s.owner_user_id "
             "FROM chat_messages m LEFT JOIN chat_sessions s ON s.id = m.session_id "
             "WHERE m.id IN (:user_message_id, :assistant_message_id)"),
        {"user_message_id": str(uuid.uuid5(identity, "user")),
         "assistant_message_id": str(uuid.uuid5(identity, "assistant"))},
    )
    return [dict(row) for row in result.mappings().fetchall()]

async def get_recent_messages(
    session: AsyncSession,
    session_id: str,
    owner_user_id: str,
    limit: int = 10,
) -> list[dict]:
    """Chọn latest N messages của phiên thuộc owner rồi trả theo thứ tự tăng dần."""
    result = await session.execute(
        text("""
            SELECT id, session_id, role, content, sources, metadata, created_at
            FROM (
                SELECT m.id, m.session_id, m.role, m.content, m.sources, m.metadata, m.created_at
                FROM chat_messages m
                JOIN chat_sessions s ON s.id = m.session_id
                WHERE m.session_id = :session_id AND s.owner_user_id = :owner_user_id
                ORDER BY m.created_at DESC, m.id DESC
                LIMIT :limit
            ) AS recent_messages
            ORDER BY created_at ASC, id ASC
        """),
        {"session_id": session_id, "owner_user_id": owner_user_id, "limit": limit},
    )
    return [dict(row) for row in result.mappings().fetchall()]

async def rename_session(
    session: AsyncSession,
    session_id: str,
    owner_user_id: str,
    title: str,
) -> bool:
    """Đổi tên session của owner; trả ``False`` khi không tìm thấy hoặc không thuộc owner."""
    result = await session.execute(
        text("""
            UPDATE chat_sessions
            SET title = :title, updated_at = now()
            WHERE id = :id AND owner_user_id = :owner_user_id
            RETURNING id
        """),
        {"id": session_id, "owner_user_id": owner_user_id, "title": title},
    )
    return result.fetchone() is not None

async def hide_session(
    session: AsyncSession,
    session_id: str,
    owner_user_id: str,
) -> bool:
    """Đặt ``hidden=true`` mà không xóa dữ liệu; ``False`` nếu thiếu ID hoặc sai owner."""
    result = await session.execute(
        text("""
            UPDATE chat_sessions
            SET hidden = true, updated_at = now()
            WHERE id = :id AND owner_user_id = :owner_user_id
            RETURNING id
        """),
        {"id": session_id, "owner_user_id": owner_user_id},
    )
    return result.fetchone() is not None

async def delete_session(
    session: AsyncSession,
    session_id: str,
    owner_user_id: str,
) -> Optional[int]:
    """Xóa hẳn một đoạn chat và tin nhắn của nó; ``None`` nếu thiếu ID hoặc sai owner.

    Điều kiện owner nằm trong cả hai câu DELETE nên không thể xóa đoạn chat người khác.
    """
    messages_result = cast(
        "CursorResult[Any]",
        await session.execute(
            text("""
                DELETE FROM chat_messages
                WHERE session_id IN (
                    SELECT id FROM chat_sessions WHERE id = :id AND owner_user_id = :owner_user_id
                )
            """),
            {"id": session_id, "owner_user_id": owner_user_id},
        ),
    )
    sessions_result = cast(
        "CursorResult[Any]",
        await session.execute(
            text("DELETE FROM chat_sessions WHERE id = :id AND owner_user_id = :owner_user_id RETURNING id"),
            {"id": session_id, "owner_user_id": owner_user_id},
        ),
    )
    if sessions_result.fetchone() is None:
        return None
    return int(messages_result.rowcount or 0)

async def touch_session(
    session: AsyncSession,
    session_id: str,
) -> bool:
    """Cập nhật timestamp ``updated_at`` của session."""
    result = await session.execute(
        text("""
            UPDATE chat_sessions
            SET updated_at = now()
            WHERE id = :id
            RETURNING id
        """),
        {"id": session_id},
    )
    return result.fetchone() is not None


async def delete_user_chat_history(session: AsyncSession, owner_user_id: str) -> dict[str, int]:
    """Chỉ xóa lịch sử chat của một người dùng.

    Không chạm schema object, knowledge store hay đoạn chat của tài khoản khác.
    """
    messages_result = cast(
        "CursorResult[Any]",
        await session.execute(
            text("""
                DELETE FROM chat_messages
                WHERE session_id IN (SELECT id FROM chat_sessions WHERE owner_user_id = :owner_user_id)
            """),
            {"owner_user_id": owner_user_id},
        ),
    )
    sessions_result = cast(
        "CursorResult[Any]",
        await session.execute(
            text("DELETE FROM chat_sessions WHERE owner_user_id = :owner_user_id"),
            {"owner_user_id": owner_user_id},
        ),
    )
    return {
        "deleted_messages": int(messages_result.rowcount or 0),
        "deleted_sessions": int(sessions_result.rowcount or 0),
    }

# ---------------------------------------------------------------------------
# Helpers tại SQLAlchemy/asyncpg JSONB boundary.
# ---------------------------------------------------------------------------

def _json_or_none(value: Any) -> Any:
    """Đổi dict/list khác rỗng thành JSON string phù hợp JSONB, còn lại giữ nguyên."""
    if value is None:
        return None
    if isinstance(value, (list, dict)) and len(value) == 0:
        return None
    # sqlalchemy.text + asyncpg cần JSON string rõ ràng cho dict/list parameters.
    return json.dumps(value, ensure_ascii=False)


# Các key nhạy cảm bị loại trước khi metadata được ghi.
_SENSITIVE_KEYS = frozenset({
    "api_key", "apikey", "api_secret", "secret", "token",
    "password", "credential", "authorization", "auth",
    "google_api_key", "llama_cloud_api_key",
    "exception", "traceback", "stack_trace", "raw_error",
})


def _sanitize_metadata(meta: dict) -> dict:
    """Loại field nhạy cảm khỏi metadata trước khi lưu."""
    if not isinstance(meta, dict):
        return {}
    def sanitize(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: sanitize(v) for k, v in value.items() if str(k).lower() not in _SENSITIVE_KEYS}
        if isinstance(value, (list, tuple)):
            return [sanitize(item) for item in value]
        return value

    return sanitize(meta)
