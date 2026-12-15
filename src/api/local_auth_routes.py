"""Tài khoản riêng: đăng ký, đăng nhập bằng tên + mật khẩu, khôi phục bằng mã, đổi mật khẩu.

Căn cứ (chi tiết trong docs/AUTH.md):
- NIST SP 800-63B-4 §3.1.1.2 (luật mật khẩu), §3.2.2 (giới hạn thử sai: chờ tăng dần,
  tối đa 100 lần sai liên tiếp rồi vô hiệu hoá), §4.2.1.1 (mã khôi phục lưu sẵn).
- OWASP Authentication Cheat Sheet: thông báo lỗi chung, không thoát sớm khi tên không tồn
  tại, đếm sai theo tài khoản, yêu cầu mật khẩu hiện tại khi đổi mật khẩu.
- OWASP Forgot Password Cheat Sheet: khôi phục xong thì huỷ mọi phiên, không tự đăng nhập.
- OWASP Session Management Cheat Sheet: cấp token phiên mới sau đăng nhập.

Mọi endpoint là POST nên đi qua ``verify_csrf`` của ứng dụng (header tuỳ biến + Origin),
chống cả login CSRF. Không log tên đăng nhập, mật khẩu hay mã.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError

from src.api.auth_routes import (
    MeResponse,
    claim_guest_chat_for,
    create_session,
    set_session_cookie,
    signed_in_response,
)
from src.auth import passwords
from src.auth.config import AuthSettings, get_auth_settings
from src.auth.identity import Principal, client_ip, open_db_session, require_user
from src.auth.tokens import keyed_hash
from src.database.repositories import auth as auth_repo

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])

# NIST SP 800-63B-4 §3.2.2: được phép tăng thời gian chờ (ví dụ 30 giây đến 1 giờ) và
# SHALL vô hiệu hoá sau không quá 100 lần sai liên tiếp. 5 lần đầu không chờ là lựa chọn
# sản phẩm để người gõ nhầm không bị phạt.
FREE_FAILURES = 5
FIRST_DELAY_SECONDS = 30
MAX_DELAY_SECONDS = 3600
MAX_CONSECUTIVE_FAILURES = 100

NOTICE_RECOVERY = "recovery_code"
NOTICE_ADMIN_RESET = "admin_reset"

_WEAK_PASSWORD_MESSAGES = {
    "too_short": f"Mật khẩu cần ít nhất {passwords.PASSWORD_MIN_CHARS} ký tự. Hãy dùng một câu dễ nhớ.",
    "too_long": f"Mật khẩu tối đa {passwords.PASSWORD_MAX_CHARS} ký tự.",
    "context_word": "Mật khẩu không được trùng tên đăng nhập, email hoặc tên dịch vụ.",
    "common": "Mật khẩu quá dễ đoán (một ký tự lặp lại hoặc dãy liên tiếp).",
    "breached": "Mật khẩu này đã xuất hiện trong các vụ lộ dữ liệu. Hãy chọn mật khẩu khác.",
}


class RegisterRequest(BaseModel):
    username: str = Field(max_length=200)
    password: str = Field(max_length=passwords.PASSWORD_INPUT_MAX_CHARS)
    email: Optional[str] = Field(default=None, max_length=1000)
    claim_session: Optional[str] = Field(default=None, max_length=200)


class LoginRequest(BaseModel):
    username: str = Field(max_length=200)
    password: str = Field(max_length=passwords.PASSWORD_INPUT_MAX_CHARS)
    claim_session: Optional[str] = Field(default=None, max_length=200)


class RecoverRequest(BaseModel):
    username: str = Field(max_length=200)
    code: str = Field(max_length=200)
    new_password: str = Field(max_length=passwords.PASSWORD_INPUT_MAX_CHARS)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(max_length=passwords.PASSWORD_INPUT_MAX_CHARS)
    new_password: str = Field(max_length=passwords.PASSWORD_INPUT_MAX_CHARS)


class CurrentPasswordRequest(BaseModel):
    current_password: str = Field(max_length=passwords.PASSWORD_INPUT_MAX_CHARS)


class RegisterResponse(MeResponse):
    # Mã khôi phục chỉ trả một lần, ngay lúc tạo; server chỉ giữ bản băm.
    recovery_code: str


class RecoveryCodeResponse(BaseModel):
    recovery_code: str


# ---------------------------------------------------------------------------
# Tiện ích
# ---------------------------------------------------------------------------

def _error(status: int, code: str, message: str, headers: Optional[dict] = None, **extra) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message, **extra}, headers=headers)


def _invalid_credentials() -> HTTPException:
    # Một thông điệp cho mọi trường hợp: sai mật khẩu, tên không tồn tại, mật khẩu bị vô hiệu.
    return _error(401, "invalid_credentials", "Tên đăng nhập hoặc mật khẩu không đúng.")


def _invalid_recovery() -> HTTPException:
    return _error(401, "invalid_recovery", "Tên đăng nhập hoặc mã khôi phục không đúng, hoặc mã đã hết hạn.")


def _too_many_attempts(seconds: int) -> HTTPException:
    return _error(
        429,
        "too_many_attempts",
        f"Bạn đã thử sai quá nhiều lần. Vui lòng thử lại sau {seconds} giây.",
        headers={"Retry-After": str(seconds)},
        retry_after=seconds,
    )


def _credential_error(exc: passwords.CredentialError) -> HTTPException:
    if exc.code == "weak_password":
        reason = exc.reason or "too_short"
        return _error(400, "weak_password", _WEAK_PASSWORD_MESSAGES.get(reason, "Mật khẩu chưa đạt yêu cầu."), reason=reason)
    if exc.code == "invalid_email":
        return _error(400, "invalid_email", "Email không hợp lệ.")
    if exc.reason == "reserved":
        return _error(400, "invalid_username", "Tên đăng nhập này không được phép dùng.", reason="reserved")
    return _error(
        400,
        "invalid_username",
        f"Tên đăng nhập gồm {passwords.USERNAME_MIN_CHARS}–{passwords.USERNAME_MAX_CHARS} ký tự: "
        "chữ không dấu, số và . _ - (không đứng đầu, cuối hoặc liền nhau).",
    )


def _service_unavailable() -> HTTPException:
    return _error(503, "auth_unavailable", "Dịch vụ xác thực tạm thời chưa sẵn sàng. Vui lòng thử lại sau.")


def _require_local_auth(settings: AuthSettings) -> None:
    if not settings.local_auth_enabled:
        raise _error(403, "local_auth_disabled", "Đăng nhập bằng tài khoản riêng đang tạm tắt.")


def _no_store(response: JSONResponse) -> JSONResponse:
    response.headers["Cache-Control"] = "no-store"
    return response


def _throttle_key(settings: AuthSettings, raw_username: str) -> str:
    """Khóa đếm sai theo tài khoản, kể cả tên chưa tồn tại (để không lộ tài khoản nào có thật)."""

    value = passwords.canonical_username_or_none(raw_username) or (raw_username or "").strip().lower()
    return keyed_hash(settings.secret_key, f"local-account:{value}")


def _as_datetime(value) -> Optional[datetime]:
    if value is None or isinstance(value, datetime):
        return value
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


async def _ensure_not_blocked(key: str, purpose: str) -> None:
    db = await open_db_session()
    try:
        async with db.begin():
            state = await auth_repo.get_throttle(db, key, purpose)
    except Exception as exc:
        logger.warning("Throttle lookup failed: error_type=%s", exc.__class__.__name__)
        raise _service_unavailable() from exc
    finally:
        await db.close()
    blocked_until = _as_datetime((state or {}).get("blocked_until"))
    if blocked_until:
        remaining = int((blocked_until - auth_repo.utc_now()).total_seconds()) + 1
        if remaining > 0:
            raise _too_many_attempts(remaining)


def failure_delay_seconds(failures: int) -> int:
    """Thời gian phải chờ sau ``failures`` lần sai liên tiếp: 0, rồi 30 s gấp đôi, tối đa 1 giờ."""

    if failures <= FREE_FAILURES:
        return 0
    return min(FIRST_DELAY_SECONDS * 2 ** (failures - FREE_FAILURES - 1), MAX_DELAY_SECONDS)


async def _register_failure(key: str, purpose: str, user_id: Optional[str]) -> None:
    """Ghi một lần sai trong transaction riêng (phải commit dù request trả lỗi)."""

    db = await open_db_session()
    try:
        async with db.begin():
            failures = await auth_repo.record_failure(db, key, purpose)
            delay = failure_delay_seconds(failures)
            if delay:
                await auth_repo.set_throttle_block(db, key, purpose, auth_repo.utc_now() + timedelta(seconds=delay))
            if purpose == "login" and user_id and failures >= MAX_CONSECUTIVE_FAILURES:
                await auth_repo.disable_password(db, user_id)
                logger.warning("Local account password disabled after %d consecutive failures", failures)
    except Exception as exc:
        logger.warning("Throttle update failed: error_type=%s", exc.__class__.__name__)
    finally:
        await db.close()


def _notice(kind: str) -> str:
    """Thông báo bảo mật dạng ``loại|thời điểm ISO`` để giao diện tự định dạng."""

    return f"{kind}|{auth_repo.utc_now().isoformat()}"


async def _verify_current_password(settings: AuthSettings, principal: Principal, password: str) -> dict:
    """Xác minh lại mật khẩu hiện tại cho thao tác nhạy cảm (OWASP: re-authentication)."""

    db = await open_db_session()
    try:
        async with db.begin():
            creds = await auth_repo.get_local_credentials_by_id(db, principal.require_user_id())
    finally:
        await db.close()
    if creds is None:
        raise _error(403, "local_account_required", "Chức năng này chỉ dành cho tài khoản riêng.")
    key = _throttle_key(settings, creds["username"] or "")
    await _ensure_not_blocked(key, "login")
    usable_hash = None if creds["password_disabled"] else creds["password_hash"]
    if not await passwords.verify_secret(usable_hash, passwords.normalize_password(password)):
        await _register_failure(key, "login", creds["id"])
        raise _invalid_credentials()
    return creds


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@router.post("/register", response_model=RegisterResponse, status_code=201)
async def register(body: RegisterRequest, request: Request):
    """Tạo tài khoản riêng rồi đăng nhập luôn; trả mã khôi phục một lần."""

    settings = get_auth_settings()
    _require_local_auth(settings)
    if not settings.local_signup_enabled:
        raise _error(403, "signup_disabled", "Đăng ký tài khoản mới đang tạm tắt.")
    try:
        username, canonical = passwords.normalize_username(body.username)
        email = passwords.normalize_email(body.email)
        password = passwords.normalize_password(body.password)
        await passwords.check_new_password(
            password, username=canonical, email=email, check_pwned=settings.pwned_passwords_check
        )
    except passwords.CredentialError as exc:
        raise _credential_error(exc) from exc

    recovery_code = passwords.new_recovery_code()
    password_hash = await passwords.hash_secret(password)
    recovery_hash = await passwords.hash_secret(passwords.normalize_recovery_code(recovery_code) or "")

    limit = settings.local_signup_ip_daily_limit
    ip_hash = keyed_hash(settings.secret_key, client_ip(request, settings)) if limit > 0 else None
    db = await open_db_session()
    try:
        async with db.begin():
            # Đếm lượt đăng ký và tạo tài khoản trong cùng transaction: tên trùng thì rollback,
            # lượt của IP không bị trừ oan.
            if ip_hash and not await auth_repo.reserve_signup_ip(
                db, ip_hash, auth_repo.utc_now().date().isoformat(), limit
            ):
                raise _error(
                    429, "signup_limited", "Mạng của bạn đã tạo quá nhiều tài khoản hôm nay. Vui lòng thử lại vào ngày mai."
                )
            user = await auth_repo.create_local_user(
                db,
                username=username,
                username_canonical=canonical,
                email=email,
                password_hash=password_hash,
                recovery_code_hash=recovery_hash,
            )
            session_token = await create_session(db, request, settings, user["id"])
    except HTTPException:
        raise
    except IntegrityError as exc:
        raise _error(409, "username_taken", "Tên đăng nhập này đã có người dùng.") from exc
    except Exception as exc:
        logger.warning("Local sign-up failed: error_type=%s", exc.__class__.__name__)
        raise _service_unavailable() from exc
    finally:
        await db.close()

    logger.info("Local account created")
    await claim_guest_chat_for(request, settings, user["id"], body.claim_session)
    payload = RegisterResponse(**signed_in_response(settings, user).model_dump(), recovery_code=recovery_code)
    response = JSONResponse(payload.model_dump(mode="json"), status_code=201)
    set_session_cookie(response, settings, session_token)
    return _no_store(response)


@router.post("/login", response_model=MeResponse)
async def login(body: LoginRequest, request: Request):
    settings = get_auth_settings()
    _require_local_auth(settings)
    key = _throttle_key(settings, body.username)
    await _ensure_not_blocked(key, "login")

    canonical = passwords.canonical_username_or_none(body.username)
    password = passwords.normalize_password(body.password)
    db = await open_db_session()
    try:
        async with db.begin():
            creds = await auth_repo.get_local_credentials(db, canonical) if canonical else None
    except Exception as exc:
        logger.warning("Local sign-in lookup failed: error_type=%s", exc.__class__.__name__)
        raise _service_unavailable() from exc
    finally:
        await db.close()

    # Tên không tồn tại hoặc mật khẩu bị vô hiệu vẫn chạy verify với hash giả (thời gian như nhau).
    usable_hash = creds["password_hash"] if creds and not creds["password_disabled"] else None
    if not await passwords.verify_secret(usable_hash, password):
        await _register_failure(key, "login", creds["id"] if creds else None)
        logger.info("Local sign-in failed")
        raise _invalid_credentials()

    new_hash = await passwords.hash_secret(password) if passwords.needs_rehash(creds["password_hash"]) else None
    db = await open_db_session()
    try:
        async with db.begin():
            await auth_repo.clear_throttle(db, key, "login")
            user = await auth_repo.record_login(db, creds["id"], new_password_hash=new_hash)
            if user and user.get("security_notice"):
                # Thông báo bảo mật trả kèm phản hồi đăng nhập này rồi xoá (chỉ hiện một lần).
                await auth_repo.pop_security_notice(db, creds["id"])
            session_token = await create_session(db, request, settings, creds["id"])
    except Exception as exc:
        logger.warning("Local sign-in persistence failed: error_type=%s", exc.__class__.__name__)
        raise _service_unavailable() from exc
    finally:
        await db.close()

    await claim_guest_chat_for(request, settings, creds["id"], body.claim_session)
    response = JSONResponse(signed_in_response(settings, user).model_dump(mode="json"))
    set_session_cookie(response, settings, session_token)
    return _no_store(response)


@router.post("/recover", response_model=RecoveryCodeResponse)
async def recover(body: RecoverRequest):
    """Đặt lại mật khẩu bằng mã khôi phục tự lưu hoặc mã do admin cấp.

    Thành công: đổi mật khẩu, cấp mã khôi phục mới, huỷ mọi phiên; không tự đăng nhập.
    """

    settings = get_auth_settings()
    _require_local_auth(settings)
    key = _throttle_key(settings, body.username)
    await _ensure_not_blocked(key, "recovery")

    canonical = passwords.canonical_username_or_none(body.username)
    new_password = passwords.normalize_password(body.new_password)
    # Kiểm tra mật khẩu mới trước để lỗi "mật khẩu yếu" không đốt lượt thử mã.
    try:
        await passwords.check_new_password(
            new_password, username=canonical or "", check_pwned=settings.pwned_passwords_check
        )
    except passwords.CredentialError as exc:
        raise _credential_error(exc) from exc

    db = await open_db_session()
    try:
        async with db.begin():
            creds = await auth_repo.get_local_credentials(db, canonical) if canonical else None
    except Exception as exc:
        logger.warning("Recovery lookup failed: error_type=%s", exc.__class__.__name__)
        raise _service_unavailable() from exc
    finally:
        await db.close()

    code = passwords.normalize_recovery_code(body.code) or "invalid"
    admin_hash = None
    if creds and creds.get("admin_reset_code_hash"):
        expires_at = _as_datetime(creds.get("admin_reset_expires_at"))
        if expires_at and expires_at > auth_repo.utc_now():
            admin_hash = creds["admin_reset_code_hash"]
    # Luôn chạy đủ hai phép verify để thời gian không phụ thuộc việc tài khoản có tồn tại.
    used_saved = await passwords.verify_secret(creds.get("recovery_code_hash") if creds else None, code)
    used_admin = await passwords.verify_secret(admin_hash, code)
    if not (used_saved or used_admin):
        await _register_failure(key, "recovery", creds["id"] if creds else None)
        logger.info("Local account recovery failed")
        raise _invalid_recovery()

    new_code = passwords.new_recovery_code()
    password_hash = await passwords.hash_secret(new_password)
    recovery_hash = await passwords.hash_secret(passwords.normalize_recovery_code(new_code) or "")
    db = await open_db_session()
    try:
        async with db.begin():
            await auth_repo.set_password(
                db,
                creds["id"],
                password_hash=password_hash,
                recovery_code_hash=recovery_hash,
                security_notice=_notice(NOTICE_ADMIN_RESET if used_admin else NOTICE_RECOVERY),
            )
            await auth_repo.delete_user_sessions(db, creds["id"])
            await auth_repo.clear_throttle(db, key, "recovery")
            await auth_repo.clear_throttle(db, key, "login")
    except Exception as exc:
        logger.warning("Recovery persistence failed: error_type=%s", exc.__class__.__name__)
        raise _service_unavailable() from exc
    finally:
        await db.close()

    logger.info("Local account recovered: method=%s", "admin_reset" if used_admin else "recovery_code")
    return _no_store(JSONResponse(RecoveryCodeResponse(recovery_code=new_code).model_dump()))


@router.post("/password", response_model=MeResponse)
async def change_password(body: ChangePasswordRequest, request: Request, principal: Principal = Depends(require_user)):
    """Đổi mật khẩu (cần mật khẩu hiện tại); huỷ mọi phiên khác và cấp phiên mới."""

    settings = get_auth_settings()
    _require_local_auth(settings)
    creds = await _verify_current_password(settings, principal, body.current_password)
    new_password = passwords.normalize_password(body.new_password)
    try:
        await passwords.check_new_password(
            new_password,
            username=(creds["username"] or "").lower(),
            email=creds.get("email"),
            check_pwned=settings.pwned_passwords_check,
        )
    except passwords.CredentialError as exc:
        raise _credential_error(exc) from exc

    password_hash = await passwords.hash_secret(new_password)
    db = await open_db_session()
    try:
        async with db.begin():
            await auth_repo.set_password(db, creds["id"], password_hash=password_hash)
            await auth_repo.delete_user_sessions(db, creds["id"])
            session_token = await create_session(db, request, settings, creds["id"])
            user = await auth_repo.get_user(db, creds["id"])
    except Exception as exc:
        logger.warning("Password change failed: error_type=%s", exc.__class__.__name__)
        raise _service_unavailable() from exc
    finally:
        await db.close()

    logger.info("Local account password changed")
    response = JSONResponse(signed_in_response(settings, user).model_dump(mode="json"))
    set_session_cookie(response, settings, session_token)
    return _no_store(response)


@router.post("/recovery-code", response_model=RecoveryCodeResponse)
async def regenerate_recovery_code(body: CurrentPasswordRequest, principal: Principal = Depends(require_user)):
    """Tạo mã khôi phục mới (mã cũ mất hiệu lực); cần mật khẩu hiện tại."""

    settings = get_auth_settings()
    _require_local_auth(settings)
    creds = await _verify_current_password(settings, principal, body.current_password)
    new_code = passwords.new_recovery_code()
    code_hash = await passwords.hash_secret(passwords.normalize_recovery_code(new_code) or "")
    db = await open_db_session()
    try:
        async with db.begin():
            await auth_repo.set_recovery_code(db, creds["id"], code_hash)
    except Exception as exc:
        logger.warning("Recovery code rotation failed: error_type=%s", exc.__class__.__name__)
        raise _service_unavailable() from exc
    finally:
        await db.close()
    logger.info("Local account recovery code rotated")
    return _no_store(JSONResponse(RecoveryCodeResponse(recovery_code=new_code).model_dump()))

