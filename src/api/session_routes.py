"""API lịch sử chat: liệt kê, đọc, đổi tên, ẩn và xóa đoạn chat của chính người gọi.

Mọi endpoint bắt buộc đăng nhập và chỉ thao tác trên phiên của chính người gọi; phiên
của người khác được báo 404 như thể không tồn tại. Không chạm kho tri thức hay answer
cache dùng chung.
"""

import json
import logging
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from src.agent.text_encoding import repair_mojibake
# Dùng chung kết nối DB và tập khóa lượt chat với chat_routes; gọi qua module để mọi
# chỗ (kể cả test) chỉ có một điểm thay thế ``_get_db_session``.
from src.api import chat_routes
from src.api.chat_routes import _log_error_type
from src.api.schemas import (
    ClearChatHistoryResponse,
    DeleteSessionResponse,
    FeedbackRequest,
    FeedbackResponse,
    HideResponse,
    MessageResponse,
    RenameRequest,
    RenameResponse,
    SessionResponse,
)
from src.auth.identity import Principal, require_user

router = APIRouter()
logger = logging.getLogger(__name__)


def _session_not_found() -> HTTPException:
    return HTTPException(status_code=404, detail={"code": "session_not_found", "message": "Không tìm thấy đoạn chat."})


@router.get("/chat/sessions", response_model=list[SessionResponse])
async def get_chat_sessions(
    include_hidden: bool = False,
    principal: Principal = Depends(require_user),
):
    """Danh sách đoạn chat của người đang đăng nhập, sorted by updated_at DESC."""
    from src.database.repositories import chat_history as repo

    db_session = await chat_routes._get_db_session()
    if db_session is None:
        raise HTTPException(status_code=503, detail="Database unavailable.")

    try:
        async with db_session.begin():
            sessions = await repo.get_sessions(
                session=db_session,
                owner_user_id=principal.require_user_id(),
                include_hidden=include_hidden,
            )

        return [
            SessionResponse(
                id=s["id"],
                title=s["title"],
                created_at=s["created_at"].isoformat() if hasattr(s.get("created_at"), "isoformat") else str(s.get("created_at") or ""),
                updated_at=s["updated_at"].isoformat() if hasattr(s.get("updated_at"), "isoformat") else str(s.get("updated_at") or ""),
                hidden=bool(s.get("hidden", False)),
            )
            for s in sessions
        ]
    except Exception as e:
        _log_error_type("Error fetching sessions:", e)
        raise HTTPException(status_code=500, detail="Failed to fetch chat sessions.")
    finally:
        await db_session.close()


@router.delete("/chat/sessions", response_model=ClearChatHistoryResponse)
async def delete_all_chat_sessions(principal: Principal = Depends(require_user)):
    """
    Xóa toàn bộ lịch sử chat của người đang đăng nhập.

    Safety:
    - Chỉ xóa chat_messages/chat_sessions của chính tài khoản này.
    - Does not drop tables.
    - Does not touch Qdrant, Neo4j, ingestion data, or indexed knowledge stores.
    - Không xóa answer cache Redis dùng chung (cache không chứa danh tính người dùng).
    """
    owner_prefix = f"{principal.owner_key}:"
    if any(key.startswith(owner_prefix) for key in chat_routes.active_requests):
        raise HTTPException(409, detail={"code": "request_in_progress", "message": "Vui lòng chờ lượt chat đang xử lý hoàn tất trước khi xóa lịch sử."})
    from src.database.repositories import chat_history as repo

    db_session = await chat_routes._get_db_session()
    if db_session is None:
        raise HTTPException(status_code=503, detail="Database unavailable.")

    try:
        async with db_session.begin():
            counts = await repo.delete_user_chat_history(session=db_session, owner_user_id=principal.require_user_id())

        return ClearChatHistoryResponse(
            ok=True,
            deleted_sessions=counts["deleted_sessions"],
            deleted_messages=counts["deleted_messages"],
        )
    except Exception as exc:
        _log_error_type("Failed to delete chat history:", exc)
        raise HTTPException(status_code=500, detail="Failed to delete chat history.")
    finally:
        await db_session.close()


@router.delete("/chat/sessions/{session_id}", response_model=DeleteSessionResponse)
async def delete_chat_session(session_id: str, principal: Principal = Depends(require_user)):
    """
    Xóa hẳn một đoạn chat của chính người gọi (session + tin nhắn) khỏi PostgreSQL.

    Khác với ``/hide`` (chỉ đặt cờ). Không chạm knowledge store hay answer cache dùng chung.
    """
    if f"{principal.owner_key}:{session_id}" in chat_routes.active_requests:
        raise HTTPException(409, detail={"code": "request_in_progress", "message": "Vui lòng chờ lượt chat đang xử lý hoàn tất trước khi xóa."})
    from src.database.repositories import chat_history as repo

    db_session = await chat_routes._get_db_session()
    if db_session is None:
        raise HTTPException(status_code=503, detail="Database unavailable.")

    try:
        async with db_session.begin():
            deleted_messages = await repo.delete_session(
                session=db_session,
                session_id=session_id,
                owner_user_id=principal.require_user_id(),
            )
        if deleted_messages is None:
            raise _session_not_found()
        return DeleteSessionResponse(ok=True, session_id=session_id, deleted_messages=deleted_messages)
    except HTTPException:
        raise
    except Exception as exc:
        _log_error_type("Failed to delete chat session:", exc)
        raise HTTPException(status_code=500, detail="Failed to delete chat session.")
    finally:
        await db_session.close()


@router.get("/chat/sessions/{session_id}/messages", response_model=list[MessageResponse])
async def get_chat_messages(
    session_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    principal: Principal = Depends(require_user),
):
    """Get messages for a specific chat session của chính người gọi."""
    from src.database.repositories import chat_history as repo
    from src.database.repositories import feedback as feedback_repo

    db_session = await chat_routes._get_db_session()
    if db_session is None:
        raise HTTPException(status_code=503, detail="Database unavailable.")

    try:
        async with db_session.begin():
            messages = await repo.get_messages(
                session=db_session,
                session_id=session_id,
                owner_user_id=principal.require_user_id(),
                limit=limit,
                offset=offset,
            )
            ratings = await feedback_repo.get_user_ratings(
                db_session,
                user_id=principal.require_user_id(),
                message_ids=[m["id"] for m in messages or [] if m["role"] == "assistant"],
            )
        if messages is None:
            raise _session_not_found()

        return [
            MessageResponse(
                id=m.get("id"),
                role=m["role"],
                content=m["content"],
                sources=_decode_json_field(m.get("sources")),
                metadata=_decode_json_field(m.get("metadata")),
                created_at=m["created_at"].isoformat() if hasattr(m.get("created_at"), "isoformat") else m.get("created_at"),
                my_rating=ratings.get(m.get("id")),
            )
            for m in messages
        ]
    except HTTPException:
        raise
    except Exception as e:
        _log_error_type("Error fetching messages:", e)
        raise HTTPException(status_code=500, detail="Failed to fetch messages.")
    finally:
        await db_session.close()


@router.post("/chat/feedback", response_model=FeedbackResponse)
async def submit_answer_feedback(body: FeedbackRequest, principal: Principal = Depends(require_user)):
    """Ghi 👍/👎 (và ghi chú tùy chọn) cho một câu trả lời đã lưu của chính người gọi."""
    from src.database.repositories import chat_history as repo
    from src.database.repositories import feedback as feedback_repo

    try:
        request_id = str(uuid.UUID(body.request_id))
    except ValueError:
        raise _answer_not_found()
    user_id = principal.require_user_id()
    comment = (body.comment or "").strip() or None

    db_session = await chat_routes._get_db_session()
    if db_session is None:
        raise HTTPException(status_code=503, detail="Database unavailable.")
    try:
        async with db_session.begin():
            rows = await repo.get_request_messages(db_session, request_id)
            answer = next((row for row in rows if row["role"] == "assistant"), None)
            # Câu trả lời của tài khoản khác được báo như không tồn tại.
            if answer is None or answer.get("owner_user_id") != user_id:
                raise _answer_not_found()
            await feedback_repo.upsert_feedback(
                db_session,
                message_id=answer["id"],
                user_id=user_id,
                request_id=request_id,
                rating=body.rating,
                comment=comment,
            )
    except HTTPException:
        raise
    except Exception as e:
        _log_error_type("Error saving answer feedback:", e)
        raise HTTPException(status_code=500, detail="Failed to save feedback.")
    finally:
        await db_session.close()

    # Gắn điểm vào trace Langfuse của đúng request; chỉ gửi con số, không gửi ghi chú.
    try:
        from src.observability import submit_evaluation_score

        submit_evaluation_score(request_id, "user_feedback", body.rating)
    except Exception as exc:  # noqa: BLE001 - quan sát lỗi không làm hỏng việc ghi phản hồi.
        logger.warning("Langfuse feedback score failed: error_type=%s", exc.__class__.__name__)
    return FeedbackResponse(rating=body.rating)


def _answer_not_found() -> HTTPException:
    return HTTPException(status_code=404, detail={"code": "answer_not_found", "message": "Không tìm thấy câu trả lời."})


def _decode_json_field(value: Any) -> Any:
    """PostgreSQL JSONB trả dict/list; SQLite (test) trả chuỗi JSON."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return None
    return value


@router.patch("/chat/sessions/{session_id}/rename", response_model=RenameResponse)
async def rename_chat_session(
    session_id: str,
    body: RenameRequest,
    principal: Principal = Depends(require_user),
):
    """Rename a chat session của chính người gọi."""
    from src.database.repositories import chat_history as repo

    body.title = repair_mojibake(body.title)

    if not body.title or not body.title.strip():
        raise HTTPException(status_code=400, detail="Title cannot be empty.")

    db_session = await chat_routes._get_db_session()
    if db_session is None:
        raise HTTPException(status_code=503, detail="Database unavailable.")

    try:
        async with db_session.begin():
            updated = await repo.rename_session(
                session=db_session,
                session_id=session_id,
                owner_user_id=principal.require_user_id(),
                title=body.title.strip(),
            )

        if not updated:
            raise _session_not_found()

        return {"status": "ok", "session_id": session_id, "title": body.title.strip()}
    except HTTPException:
        raise
    except Exception as e:
        _log_error_type("Error renaming session:", e)
        raise HTTPException(status_code=500, detail="Failed to rename session.")
    finally:
        await db_session.close()


@router.patch("/chat/sessions/{session_id}/hide", response_model=HideResponse)
async def hide_chat_session(session_id: str, principal: Principal = Depends(require_user)):
    """
    Hide a chat session của chính người gọi by setting hidden=true.
    Does NOT delete any data from the database.
    """
    from src.database.repositories import chat_history as repo

    db_session = await chat_routes._get_db_session()
    if db_session is None:
        raise HTTPException(status_code=503, detail="Database unavailable.")

    try:
        async with db_session.begin():
            updated = await repo.hide_session(
                session=db_session,
                session_id=session_id,
                owner_user_id=principal.require_user_id(),
            )

        if not updated:
            raise _session_not_found()

        return {"status": "ok", "session_id": session_id, "hidden": True}
    except HTTPException:
        raise
    except Exception as e:
        _log_error_type("Error hiding session:", e)
        raise HTTPException(status_code=500, detail="Failed to hide session.")
    finally:
        await db_session.close()
