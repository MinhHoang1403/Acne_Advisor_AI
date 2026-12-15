"""API trang quản trị: quản lý tài khoản người dùng và nạp tài liệu vào kho tri thức.

Phân quyền:
- Admin chính (``ADMIN_OWNER_EMAIL``) bổ nhiệm/gỡ admin phụ, xóa tài khoản thường và
  sửa/xóa tài liệu đã nạp.
- Admin phụ chỉ xóa được tài khoản thường và nạp thêm tài liệu.
- Không ai đổi quyền hay xóa được admin chính, và không ai tự xóa chính mình ở đây.
- Tài khoản riêng (tên đăng nhập + mật khẩu) hiện chung danh sách với tài khoản Google nhưng
  không được bổ nhiệm admin (chỉ một yếu tố xác thực). Admin cấp được mã đặt lại mật khẩu cho
  tài khoản riêng: admin chính cho mọi tài khoản riêng, admin phụ chỉ cho tài khoản thường.
- Tài liệu gốc của hệ thống không sửa/xóa được qua API này (xem ``src/ingestion/library.py``).
Mọi quyết định quyền đều tính ở server từ phiên đăng nhập, không tin dữ liệu client.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.auth import passwords
from src.auth.identity import (
    Principal,
    open_db_session,
    require_admin,
    require_owner,
    user_role,
)
from src.database.repositories import auth as auth_repo
from src.ingestion import library

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["admin"])


class AdminUser(BaseModel):
    id: str
    email: Optional[str] = None
    display_name: str
    avatar_url: Optional[str] = None
    role: Literal["owner", "admin", "user"]
    chat_count: int = 0
    created_at: Optional[datetime] = None
    last_login_at: Optional[datetime] = None
    auth_provider: Literal["google", "local"] = "google"
    username: Optional[str] = None
    # Tài khoản riêng: mật khẩu bị vô hiệu sau 100 lần sai; hạn của mã đặt lại đang hiệu lực.
    password_disabled: bool = False
    reset_code_expires_at: Optional[datetime] = None


class ResetCodeResponse(BaseModel):
    code: str
    expires_at: datetime


class NegativeFeedback(BaseModel):
    request_id: str
    question: Optional[str] = None
    answer: str
    comment: Optional[str] = None
    updated_at: Optional[datetime] = None


class RoleUpdateRequest(BaseModel):
    role: Literal["admin", "user"]


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


def _service_unavailable() -> HTTPException:
    return _error(503, "admin_unavailable", "Dịch vụ quản trị tạm thời chưa sẵn sàng.")


def _admin_user(row: dict) -> AdminUser:
    return AdminUser(
        id=row["id"],
        email=row.get("email"),
        display_name=row.get("display_name") or "Người dùng",
        avatar_url=row.get("avatar_url"),
        role=user_role(row),
        chat_count=int(row.get("chat_count") or 0),
        created_at=row.get("created_at") or None,
        last_login_at=row.get("last_login_at") or None,
        auth_provider=row.get("auth_provider") or "google",
        username=row.get("username"),
        password_disabled=bool(row.get("password_disabled")),
        reset_code_expires_at=_active_reset_expiry(row.get("admin_reset_expires_at")),
    )


def _active_reset_expiry(value) -> Optional[datetime]:
    """Chỉ trả hạn của mã đặt lại còn hiệu lực (SQLite test trả chuỗi, PostgreSQL trả datetime)."""

    if value is None:
        return None
    expires_at = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    return expires_at if expires_at > auth_repo.utc_now() else None


async def _load_target(db, user_id: str) -> dict:
    target = await auth_repo.get_user(db, user_id)
    if target is None:
        raise _error(404, "user_not_found", "Không tìm thấy tài khoản này.")
    return target


@router.get("/users", response_model=list[AdminUser])
async def list_users(_principal: Principal = Depends(require_admin)):
    db = await open_db_session()
    try:
        async with db.begin():
            rows = await auth_repo.list_users(db)
    except Exception as exc:
        logger.warning("Admin user list failed: error_type=%s", exc.__class__.__name__)
        raise _service_unavailable() from exc
    finally:
        await db.close()
    users = [_admin_user(row) for row in rows]
    # Admin chính luôn đứng đầu, rồi admin phụ, rồi tài khoản thường (giữ thứ tự đăng nhập gần nhất).
    rank = {"owner": 0, "admin": 1, "user": 2}
    return sorted(users, key=lambda user: rank[user.role])


# Độ dài trích câu trả lời hiển thị trong bảng; câu đầy đủ vẫn nằm trong lịch sử chat.
_ANSWER_EXCERPT_CHARS = 600


@router.get("/feedback", response_model=list[NegativeFeedback])
async def list_negative_feedback(_principal: Principal = Depends(require_admin)):
    """Các câu trả lời bị 👎 gần nhất (không kèm danh tính người đánh giá)."""
    from src.database.repositories import feedback as feedback_repo

    db = await open_db_session()
    try:
        async with db.begin():
            rows = await feedback_repo.list_recent_negative(db, limit=50)
            # Câu hỏi là message "user" của cùng request, ID suy ra tất định từ request_id.
            question_ids = {
                row["request_id"]: str(uuid.uuid5(uuid.UUID(row["request_id"]), "user")) for row in rows
            }
            questions = await feedback_repo.get_message_contents(db, list(question_ids.values()))
    except Exception as exc:
        logger.warning("Admin feedback list failed: error_type=%s", exc.__class__.__name__)
        raise _service_unavailable() from exc
    finally:
        await db.close()
    return [
        NegativeFeedback(
            request_id=row["request_id"],
            question=questions.get(question_ids[row["request_id"]]),
            answer=row["answer"][:_ANSWER_EXCERPT_CHARS],
            comment=row.get("comment"),
            updated_at=row.get("updated_at"),
        )
        for row in rows
    ]


@router.put("/users/{user_id}/role", response_model=AdminUser)
async def update_role(user_id: str, body: RoleUpdateRequest, principal: Principal = Depends(require_owner)):
    """Chỉ admin chính: bổ nhiệm tài khoản thường thành admin phụ hoặc gỡ quyền admin phụ."""

    if user_id == principal.require_user_id():
        raise _error(400, "cannot_change_self", "Không thể tự đổi quyền của chính mình.")
    db = await open_db_session()
    try:
        async with db.begin():
            target = await _load_target(db, user_id)
            if user_role(target) == "owner":
                raise _error(403, "owner_protected", "Không thể thay đổi quyền của admin chính.")
            if body.role == "admin" and target.get("auth_provider") == "local":
                # NIST SP 800-63B-4 §2.2: quyền quản trị cần xác thực hai yếu tố; tài khoản
                # riêng mới chỉ có mật khẩu.
                raise _error(
                    403,
                    "local_account_not_promotable",
                    "Tài khoản riêng chưa có xác thực hai lớp nên không thể làm admin.",
                )
            await auth_repo.set_user_role(db, user_id, body.role)
            target["role"] = body.role
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Admin role update failed: error_type=%s", exc.__class__.__name__)
        raise _service_unavailable() from exc
    finally:
        await db.close()
    logger.info("Admin role updated: role=%s", body.role)
    return _admin_user(target)


@router.delete("/users/{user_id}")
async def delete_user(user_id: str, principal: Principal = Depends(require_admin)):
    """Xóa tài khoản thường cùng toàn bộ chat; admin phải được gỡ quyền trước khi xóa."""

    if user_id == principal.require_user_id():
        raise _error(400, "cannot_delete_self", "Không thể tự xóa tài khoản của chính mình.")
    db = await open_db_session()
    try:
        async with db.begin():
            target = await _load_target(db, user_id)
            role = user_role(target)
            if role == "owner":
                raise _error(403, "owner_protected", "Không thể xóa tài khoản admin chính.")
            if role == "admin":
                raise _error(
                    403,
                    "admin_protected",
                    "Không thể xóa tài khoản admin. Admin chính cần gỡ quyền admin trước.",
                )
            await auth_repo.delete_user(db, user_id)
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Admin user delete failed: error_type=%s", exc.__class__.__name__)
        raise _service_unavailable() from exc
    finally:
        await db.close()
    logger.info("Admin deleted a user account")
    return {"deleted": True}


# Mã đặt lại do admin cấp hết hạn sau 24 giờ: mốc NIST SP 800-63B-4 §4.2.1.2 đặt cho mã
# khôi phục gửi qua email (kênh gần nhất với việc admin trao mã cho người dùng).
RESET_CODE_TTL = timedelta(hours=24)


@router.post("/users/{user_id}/reset-code", response_model=ResetCodeResponse)
async def issue_reset_code(user_id: str, principal: Principal = Depends(require_admin)):
    """Cấp mã đặt lại mật khẩu dùng một lần cho tài khoản riêng bị mất cả mật khẩu lẫn mã khôi phục.

    Đường khôi phục cuối qua người hỗ trợ (OWASP Forgot Password Cheat Sheet). Admin phải tự
    xác minh chủ tài khoản ngoài hệ thống trước khi trao mã. Mã chỉ trả một lần.
    """

    if user_id == principal.require_user_id():
        raise _error(400, "cannot_reset_self", "Không thể tự cấp mã đặt lại cho chính mình.")
    code = passwords.new_recovery_code()
    code_hash = await passwords.hash_secret(passwords.normalize_recovery_code(code) or "")
    expires_at = auth_repo.utc_now() + RESET_CODE_TTL
    db = await open_db_session()
    try:
        async with db.begin():
            target = await _load_target(db, user_id)
            if target.get("auth_provider") != "local":
                raise _error(404, "user_not_found", "Chỉ cấp được mã đặt lại cho tài khoản riêng.")
            # Admin phụ chỉ cấp cho tài khoản thường (tài khoản riêng luôn là "user"; kiểm tra
            # thêm cột role phòng dữ liệu bị sửa tay).
            if user_role(principal.user) != "owner" and target.get("role") == "admin":
                raise _error(403, "admin_protected", "Chỉ admin chính được cấp mã cho tài khoản này.")
            await auth_repo.set_admin_reset_code(
                db, user_id, code_hash=code_hash, expires_at=expires_at, issued_by=principal.require_user_id()
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Admin reset code issue failed: error_type=%s", exc.__class__.__name__)
        raise _service_unavailable() from exc
    finally:
        await db.close()
    logger.info("Admin issued a password reset code")
    response = JSONResponse(ResetCodeResponse(code=code, expires_at=expires_at).model_dump(mode="json"))
    response.headers["Cache-Control"] = "no-store"
    return response


# ---------------------------------------------------------------------------
# Quản lý bộ tài liệu của kho tri thức
# ---------------------------------------------------------------------------

_runner_task: Optional[asyncio.Task] = None


def _library_error(exc: library.LibraryError) -> HTTPException:
    return _error(exc.status, exc.code, exc.message)


def _actor(principal: Principal) -> str:
    user = principal.signed_in_user()
    return str(user.get("display_name") or user.get("google_name") or user.get("email") or user.get("username") or "Admin")


async def _spawn_library_process(command: str, job_id: str) -> None:
    # Tiến trình con giữ phần build nặng CPU ngoài event loop phục vụ chat.
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "src.ingestion.library", command, job_id
    )
    await process.wait()


async def _drain_library_jobs() -> None:
    """Chạy lần lượt từng job: khôi phục job bị ngắt trước, rồi tới job đang chờ."""

    for job_id in library.interrupted_jobs():
        await _spawn_library_process("recover", job_id)
    while True:
        queued = [job for job in library.list_jobs(limit=1000) if job.get("status") == "queued"]
        if not queued:
            return
        job_id = min(queued, key=lambda job: job.get("created_at") or "")["id"]
        await _spawn_library_process("run", job_id)
        if library.load_job(job_id).get("status") in library.ACTIVE_STATUSES:
            # Tiến trình con chết mà chưa kịp ghi kết quả: khôi phục ngay để không kẹt kho.
            await _spawn_library_process("recover", job_id)


def start_library_runner() -> None:
    """Khởi động (nếu chưa chạy) vòng xử lý job; gọi lúc startup và sau mỗi job mới."""

    global _runner_task
    if _runner_task is None or _runner_task.done():
        _runner_task = asyncio.get_running_loop().create_task(_drain_library_jobs())


async def resume_library_jobs() -> None:
    try:
        if library.interrupted_jobs() or library.active_job() is not None:
            start_library_runner()
    except Exception as exc:  # noqa: BLE001 - lỗi đọc job không được chặn API khởi động.
        logger.warning("Knowledge library resume failed: error_type=%s", exc.__class__.__name__)


async def _read_upload(file: Optional[UploadFile]) -> tuple[Optional[str], Optional[bytes]]:
    if file is None or not file.filename:
        return None, None
    content = await file.read(library.MAX_UPLOAD_BYTES + 1)
    if len(content) > library.MAX_UPLOAD_BYTES:
        raise _error(413, "file_too_large", "Tệp vượt quá 25 MB.")
    return file.filename, content


async def _create_job(kind: library.JobKind, **values: Any) -> dict:
    try:
        job = await asyncio.to_thread(library.create_job, kind, **values)
    except library.LibraryError as exc:
        raise _library_error(exc) from exc
    start_library_runner()
    logger.info("Knowledge library job queued: kind=%s", kind)
    return job


@router.get("/knowledge")
async def knowledge_overview(principal: Principal = Depends(require_admin)):
    try:
        overview = await asyncio.to_thread(library.list_documents)
        jobs = await asyncio.to_thread(library.list_jobs)
    except library.LibraryError as exc:
        raise _library_error(exc) from exc
    return {
        **overview,
        "jobs": jobs,
        "can_edit": user_role(principal.user) == "owner",
        "max_upload_bytes": library.MAX_UPLOAD_BYTES,
        "supported_types": sorted(library.MEDIA_TYPES),
    }


@router.post("/knowledge/documents", status_code=202)
async def add_document(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
    authority: Optional[str] = Form(None),
    original_url: Optional[str] = Form(None),
    principal: Principal = Depends(require_admin),
):
    """Admin chính và admin phụ: nạp thêm tài liệu, hệ thống tự build và kích hoạt kho mới."""

    filename, content = await _read_upload(file)
    return await _create_job(
        "add",
        actor=_actor(principal),
        title=title,
        authority=authority,
        original_url=original_url,
        filename=filename,
        content=content,
    )


@router.patch("/knowledge/documents/{source_id}", status_code=202)
async def update_document(
    source_id: str,
    file: Optional[UploadFile] = File(None),
    title: Optional[str] = Form(None),
    authority: Optional[str] = Form(None),
    original_url: Optional[str] = Form(None),
    principal: Principal = Depends(require_owner),
):
    """Chỉ admin chính: sửa thông tin hoặc thay tệp của tài liệu đã nạp."""

    filename, content = await _read_upload(file)
    return await _create_job(
        "update",
        actor=_actor(principal),
        source_id=source_id,
        title=title,
        authority=authority,
        original_url=original_url,
        filename=filename,
        content=content,
    )


@router.delete("/knowledge/documents/{source_id}", status_code=202)
async def delete_document(source_id: str, principal: Principal = Depends(require_owner)):
    """Chỉ admin chính: gỡ tài liệu đã nạp khỏi kho (kho được build lại không có nó)."""

    return await _create_job("delete", actor=_actor(principal), source_id=source_id)


@router.get("/knowledge/jobs/{job_id}")
async def knowledge_job(job_id: str, _principal: Principal = Depends(require_admin)):
    try:
        return await asyncio.to_thread(library.load_job, job_id)
    except library.LibraryError as exc:
        raise _library_error(exc) from exc
