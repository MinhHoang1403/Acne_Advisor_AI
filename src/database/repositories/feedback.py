"""Repository phản hồi 👍/👎 của người dùng đăng nhập cho từng câu trả lời.

Caller cấp ``AsyncSession`` và sở hữu transaction. Mỗi tài khoản chỉ có một đánh giá cho
một câu trả lời (khóa chính ``(message_id, user_id)``); đánh giá lại thì ghi đè. Bảng có
khóa ngoại ``ON DELETE CASCADE`` tới ``chat_messages`` nên xóa lịch sử là xóa luôn phản hồi.
Ghi chú chỉ nằm trong PostgreSQL của dự án, không gửi sang dịch vụ quan sát bên ngoài.
"""

from __future__ import annotations

from typing import Optional

from sqlalchemy import bindparam, text
from sqlalchemy.ext.asyncio import AsyncSession

COMMENT_MAX_LENGTH = 500


async def upsert_feedback(
    session: AsyncSession,
    *,
    message_id: str,
    user_id: str,
    request_id: str,
    rating: int,
    comment: Optional[str],
) -> None:
    """Ghi hoặc ghi đè đánh giá của một tài khoản cho một câu trả lời."""

    await session.execute(
        text("""
            INSERT INTO answer_feedback (message_id, user_id, request_id, rating, comment)
            VALUES (:message_id, :user_id, :request_id, :rating, :comment)
            ON CONFLICT (message_id, user_id) DO UPDATE
            SET rating = EXCLUDED.rating, comment = EXCLUDED.comment, updated_at = now()
        """),
        {
            "message_id": message_id,
            "user_id": user_id,
            "request_id": request_id,
            "rating": rating,
            "comment": comment,
        },
    )


async def get_user_ratings(
    session: AsyncSession, *, user_id: str, message_ids: list[str]
) -> dict[str, int]:
    """Đánh giá của chính người gọi cho các câu trả lời đang hiển thị."""

    if not message_ids:
        return {}
    result = await session.execute(
        text(
            "SELECT message_id, rating FROM answer_feedback "
            "WHERE user_id = :user_id AND message_id IN :message_ids"
        ).bindparams(bindparam("message_ids", expanding=True)),
        {"user_id": user_id, "message_ids": message_ids},
    )
    return {row["message_id"]: int(row["rating"]) for row in result.mappings()}


async def list_recent_negative(session: AsyncSession, *, limit: int = 50) -> list[dict]:
    """Các câu trả lời bị 👎 gần nhất kèm câu hỏi, để admin chọn ca đưa vào bộ đánh giá."""

    result = await session.execute(
        text("""
            SELECT f.message_id, f.request_id, f.comment, f.updated_at,
                   m.session_id, m.content AS answer
            FROM answer_feedback f
            JOIN chat_messages m ON m.id = f.message_id
            WHERE f.rating = -1
            ORDER BY f.updated_at DESC
            LIMIT :limit
        """),
        {"limit": limit},
    )
    return [dict(row) for row in result.mappings().fetchall()]


async def get_message_contents(session: AsyncSession, message_ids: list[str]) -> dict[str, str]:
    """Nội dung các message theo ID (dùng để lấy câu hỏi đi kèm câu trả lời bị 👎)."""

    if not message_ids:
        return {}
    result = await session.execute(
        text("SELECT id, content FROM chat_messages WHERE id IN :ids").bindparams(
            bindparam("ids", expanding=True)
        ),
        {"ids": message_ids},
    )
    return {row["id"]: row["content"] for row in result.mappings()}
