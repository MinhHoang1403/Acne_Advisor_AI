"""Bản ghi tạm các lượt chat của khách để chuyển sang tài khoản khi đăng nhập.

Chat của khách KHÔNG được lưu PostgreSQL. Server giữ bản ghi tạm trong Redis với TTL
ngắn, khóa theo (cookie khách đã băm, session_id), để khi khách đăng nhập ngay trong
đoạn chat đang mở thì đúng nội dung do server sinh ra được chuyển vào tài khoản —
client không thể tự gửi lên câu trả lời giả mạo. Reload trang tạo đoạn chat mới nên
bản cũ không còn được yêu cầu chuyển và tự hết hạn. Redis lỗi thì bỏ qua (fail-open).
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from src.auth.config import get_auth_settings

logger = logging.getLogger(__name__)

_SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_STORED_TURNS = 20


def valid_session_id(value: Optional[str]) -> bool:
    return bool(value) and bool(_SESSION_ID_PATTERN.match(value))


def _key(guest_hash: str, session_id: str) -> str:
    return f"acne:guest_chat:{guest_hash}:{session_id}"


async def _redis():
    from src.cache.redis_cache import get_redis

    return await get_redis(require_cache_enabled=False)


async def append_turn(
    *,
    guest_hash: str,
    session_id: str,
    request_id: str,
    user_message: str,
    assistant_answer: str,
    sources: list,
    metadata: dict[str, Any],
) -> None:
    if not valid_session_id(session_id):
        return
    try:
        client = await _redis()
        if client is None:
            return
        key = _key(guest_hash, session_id)
        record = json.dumps(
            {
                "request_id": request_id,
                "user": user_message,
                "assistant": assistant_answer,
                "sources": sources,
                "metadata": metadata,
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
            ensure_ascii=False,
        )
        await client.rpush(key, record)
        await client.ltrim(key, -MAX_STORED_TURNS, -1)
        await client.expire(key, get_auth_settings().guest_transcript_ttl_seconds)
    except Exception as exc:
        logger.warning("Guest transcript stash failed open: error_type=%s", exc.__class__.__name__)


async def pop_transcript(guest_hash: str, session_id: str) -> list[dict[str, Any]]:
    """Đọc rồi xóa bản ghi tạm; trả danh sách lượt chat hợp lệ theo thứ tự."""

    if not valid_session_id(session_id):
        return []
    try:
        client = await _redis()
        if client is None:
            return []
        key = _key(guest_hash, session_id)
        raw_items = await client.lrange(key, 0, -1)
        await client.delete(key)
    except Exception as exc:
        logger.warning("Guest transcript read failed open: error_type=%s", exc.__class__.__name__)
        return []
    turns = []
    for raw in raw_items or []:
        try:
            item = json.loads(raw)
            uuid.UUID(str(item["request_id"]))
            if isinstance(item.get("user"), str) and isinstance(item.get("assistant"), str):
                turns.append(item)
        except (ValueError, KeyError, TypeError):
            continue
    return turns
