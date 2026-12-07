"""Endpoint đăng nhập Google, đăng xuất, trạng thái người gọi và hồ sơ cá nhân.

Luồng: ``GET /auth/google/login`` → Google → ``GET /auth/google/callback`` → trang chính.
Cookie phiên: HttpOnly, Secure, SameSite=Lax, Path=/ (tiền tố ``__Host-`` khi Secure).
Không log token, code hay ID token; lỗi trả về client chỉ là mã ngắn.
"""

from __future__ import annotations

import hmac
import logging
import re
import secrets
import uuid
from datetime import date, datetime, timedelta
from typing import Literal, Optional
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from src.auth import google_oidc
from src.auth.config import AuthSettings, get_auth_settings
from src.auth.guest_transcript import pop_transcript, valid_session_id
from src.auth.identity import (
    GUEST_COOKIE,
    OAUTH_COOKIE,
    SESSION_COOKIE,
    Principal,
    load_principal,
    open_db_session,
    require_user,
    user_role,
)
from src.auth.tokens import hash_token, new_token, pkce_pair, sign_payload, verify_payload
from src.database.repositories import auth as auth_repo
from src.database.repositories import chat_history as chat_repo

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])

GUEST_COOKIE_MAX_AGE = 365 * 24 * 3600
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


class UserProfile(BaseModel):
    # UUID nội bộ (không phải Google sub); frontend dùng để tách cache theo tài khoản.
    id: str
    display_name: str
    email: Optional[str] = None
    google_name: Optional[str] = None
    avatar_url: Optional[str] = None
    birth_date: Optional[date] = None
    gender: Optional[str] = None
    skin_type: Optional[str] = None
    interests: Optional[str] = None
    bio: Optional[str] = None
    # owner = admin chính, admin = admin phụ, user = tài khoản thường.
    role: Literal["owner", "admin", "user"] = "user"


class GuestQuota(BaseModel):
    questions_used: int
    question_limit: int
    questions_remaining: int


class MeResponse(BaseModel):
    authenticated: bool
    login_available: bool
    user: Optional[UserProfile] = None
    guest: Optional[GuestQuota] = None


Gender = Literal["female", "male", "other"]
SkinType = Literal["oily", "dry", "combination", "normal", "sensitive"]
INTERESTS_MAX_CHARS = 300
BIO_MAX_CHARS = 500
EARLIEST_BIRTH_DATE = date(1900, 1, 1)


class ProfileUpdateRequest(BaseModel):
    """Cập nhật một phần: chỉ trường có mặt trong body được ghi; ``null`` xoá giá trị."""

    display_name: Optional[str] = Field(default=None, max_length=200)
    birth_date: Optional[date] = None
    gender: Optional[Gender] = None
    skin_type: Optional[SkinType] = None
    interests: Optional[str] = Field(default=None, max_length=2000)
    bio: Optional[str] = Field(default=None, max_length=2000)


def _set_cookie(response, settings: AuthSettings, base_name: str, value: str, max_age: int) -> None:
    response.set_cookie(
        settings.cookie_name(base_name),
        value,
        max_age=max_age,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        path="/",
    )


def _delete_cookie(response, settings: AuthSettings, base_name: str) -> None:
    response.delete_cookie(
        settings.cookie_name(base_name), path="/", secure=settings.cookie_secure, httponly=True, samesite="lax"
    )


def _profile(user: dict) -> UserProfile:
    return UserProfile(
        id=user["id"],
        display_name=user["display_name"],
        email=user.get("email"),
        google_name=user.get("google_name"),
        avatar_url=user.get("avatar_url"),
        birth_date=user.get("birth_date") or None,
        gender=user.get("gender"),
        skin_type=user.get("skin_type"),
        interests=user.get("interests"),
        bio=user.get("bio"),
        role=user_role(user),
    )


def _clean_text(value: Optional[str]) -> str:
    return " ".join(_CONTROL_CHARS.sub(" ", value or "").split())


def _invalid_profile(code: str, message: str) -> HTTPException:
    return HTTPException(400, detail={"code": code, "message": message})


def _profile_changes(body: ProfileUpdateRequest) -> dict:
    """Chuẩn hoá và kiểm tra các trường được gửi lên thành giá trị cột."""

    changes: dict = {}
    fields = body.model_fields_set
    if "display_name" in fields:
        display_name = _clean_text(body.display_name)
        if not display_name or len(display_name) > auth_repo.DISPLAY_NAME_MAX_CHARS:
            raise _invalid_profile(
                "invalid_display_name", f"Tên hiển thị phải có từ 1 đến {auth_repo.DISPLAY_NAME_MAX_CHARS} ký tự."
            )
        changes["display_name"] = display_name
    if "birth_date" in fields:
        birth_date = body.birth_date
        if birth_date is not None and not EARLIEST_BIRTH_DATE <= birth_date <= date.today():
            raise _invalid_profile("invalid_birth_date", "Ngày sinh không hợp lệ.")
        changes["birth_date"] = birth_date.isoformat() if birth_date else None
    for name in ("gender", "skin_type"):
        if name in fields:
            changes[name] = getattr(body, name)
    for name, limit, label in (("interests", INTERESTS_MAX_CHARS, "Sở thích"), ("bio", BIO_MAX_CHARS, "Giới thiệu")):
        if name in fields:
            # Giữ xuống dòng cho phần giới thiệu, chỉ bỏ ký tự điều khiển khác.
            raw = getattr(body, name) or ""
            value = "\n".join(_clean_text(line) for line in raw.splitlines()).strip()
            if len(value) > limit:
                raise _invalid_profile(f"invalid_{name}", f"{label} tối đa {limit} ký tự.")
            changes[name] = value or None
    return changes


def _redirect_after_login(settings: AuthSettings, error: Optional[str] = None) -> RedirectResponse:
    target = settings.post_login_redirect
    if error:
        separator = "&" if "?" in target else "?"
        target = f"{target}{separator}{urlencode({'login_error': error})}"
    return RedirectResponse(target, status_code=303)


@router.get("/me", response_model=MeResponse)
async def read_me(request: Request):
    """Trạng thái người gọi; cấp cookie khách nếu chưa có để giới hạn câu hỏi ở server."""

    settings = get_auth_settings()
    principal = await load_principal(request)
    if principal is not None and principal.kind == "user":
        return MeResponse(authenticated=True, login_available=settings.google_configured, user=_profile(principal.signed_in_user()))

    limit = settings.guest_question_limit
    guest_token = None
    db = await open_db_session()
    try:
        async with db.begin():
            if principal is None:
                guest_token = new_token()
                guest_hash = hash_token(guest_token)
                await auth_repo.create_guest(db, guest_hash)
            else:
                guest_hash = principal.require_guest_hash()
            used = await auth_repo.get_guest_question_count(db, guest_hash) or 0
    except Exception as exc:
        logger.warning("Guest identity unavailable: error_type=%s", exc.__class__.__name__)
        raise HTTPException(503, detail={"code": "auth_unavailable", "message": "Dịch vụ xác thực tạm thời chưa sẵn sàng."}) from exc
    finally:
        await db.close()

    payload = MeResponse(
        authenticated=False,
        login_available=settings.google_configured,
        # Không giới hạn thì không trả hạn mức, giao diện ẩn dòng "Còn x/y lượt".
        guest=(
            GuestQuota(questions_used=used, question_limit=limit, questions_remaining=max(0, limit - used))
            if settings.guest_limits_enabled
            else None
        ),
    )
    response = JSONResponse(payload.model_dump(mode="json"))
    response.headers["Cache-Control"] = "no-store"
    if guest_token:
        _set_cookie(response, settings, GUEST_COOKIE, guest_token, GUEST_COOKIE_MAX_AGE)
    return response


@router.patch("/me", response_model=MeResponse)
async def update_me(body: ProfileUpdateRequest, principal: Principal = Depends(require_user)):
    """Chỉ sửa hồ sơ của chính người đang đăng nhập (user_id lấy từ phiên, không từ client)."""

    changes = _profile_changes(body)
    db = await open_db_session()
    try:
        async with db.begin():
            user = await auth_repo.update_profile(db, principal.require_user_id(), changes)
    finally:
        await db.close()
    if user is None:
        raise HTTPException(401, detail={"code": "login_required", "message": "Vui lòng đăng nhập lại."})
    return MeResponse(authenticated=True, login_available=get_auth_settings().google_configured, user=_profile(user))


@router.post("/logout")
async def logout(request: Request):
    settings = get_auth_settings()
    token = request.cookies.get(settings.cookie_name(SESSION_COOKIE))
    if token:
        db = await open_db_session()
        try:
            async with db.begin():
                await auth_repo.delete_auth_session(db, hash_token(token))
        except Exception as exc:
            logger.warning("Logout session delete failed: error_type=%s", exc.__class__.__name__)
        finally:
            await db.close()
    response = JSONResponse({"ok": True})
    _delete_cookie(response, settings, SESSION_COOKIE)
    return response


@router.get("/google/login")
async def google_login(request: Request, claim_session: Optional[str] = None):
    """Tạo state/nonce/PKCE, lưu trong cookie ký HMAC rồi chuyển sang Google.

    Redirect URI được chọn theo domain người dùng đang truy cập (localhost hoặc domain
    công khai) để cookie phiên được đặt đúng domain đó.
    """

    settings = get_auth_settings()
    if not settings.google_configured:
        return _redirect_after_login(settings, "not_configured")
    state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(32)
    verifier, challenge = pkce_pair()
    claim = claim_session if valid_session_id(claim_session) else None
    redirect_uri = settings.redirect_uri_for_host(request.headers.get("host"))
    signed = sign_payload(
        settings.secret_key,
        {"state": state, "nonce": nonce, "verifier": verifier, "claim": claim, "redirect_uri": redirect_uri},
        settings.oauth_state_ttl_seconds,
    )
    url = google_oidc.build_authorization_url(
        settings, state=state, nonce=nonce, code_challenge=challenge, redirect_uri=redirect_uri
    )
    response = RedirectResponse(url, status_code=303)
    response.headers["Cache-Control"] = "no-store"
    _set_cookie(response, settings, OAUTH_COOKIE, signed, settings.oauth_state_ttl_seconds)
    return response


@router.get("/google/callback")
async def google_callback(
    request: Request,
    code: Optional[str] = None,
    state: Optional[str] = None,
    error: Optional[str] = None,
):
    settings = get_auth_settings()
    pending = verify_payload(settings.secret_key, request.cookies.get(settings.cookie_name(OAUTH_COOKIE)))

    def fail(reason: str) -> RedirectResponse:
        response = _redirect_after_login(settings, reason)
        _delete_cookie(response, settings, OAUTH_COOKIE)
        return response

    if error:
        return fail("access_denied")
    # state phải khớp giá trị trong cookie ký HMAC của chính trình duyệt này (chống CSRF đăng nhập).
    if not pending or not state or not code or not hmac.compare_digest(str(pending.get("state", "")), state):
        return fail("invalid_state")
    if not settings.google_configured:
        return fail("not_configured")

    # Dùng lại đúng redirect URI của bước login (nằm trong cookie đã ký); URI không còn
    # trong danh sách cấu hình thì quay về mặc định.
    redirect_uri = str(pending.get("redirect_uri") or "")
    if not settings.is_allowed_redirect_uri(redirect_uri):
        redirect_uri = settings.google_redirect_uri

    try:
        tokens = await google_oidc.exchange_code_for_tokens(
            settings, code=code, code_verifier=str(pending["verifier"]), redirect_uri=redirect_uri
        )
        claims = await google_oidc.verify_id_token(settings, tokens["id_token"], expected_nonce=str(pending["nonce"]))
    except google_oidc.GoogleAuthError as exc:
        logger.warning("Google sign-in rejected: reason=%s", exc.code)
        return fail(exc.code)

    session_token = new_token()
    previous_token = request.cookies.get(settings.cookie_name(SESSION_COOKIE))
    db = await open_db_session()
    try:
        async with db.begin():
            user = await auth_repo.upsert_google_user(db, claims)
            if previous_token:
                # Luôn cấp token mới khi đăng nhập để chống session fixation.
                await auth_repo.delete_auth_session(db, hash_token(previous_token))
            await auth_repo.create_auth_session(
                db, token_hash=hash_token(session_token), user_id=user["id"], ttl_seconds=settings.session_ttl_seconds
            )
    except Exception as exc:
        logger.warning("Sign-in persistence failed: error_type=%s", exc.__class__.__name__)
        return fail("server_error")
    finally:
        await db.close()

    guest_token = request.cookies.get(settings.cookie_name(GUEST_COOKIE))
    if pending.get("claim") and guest_token:
        await _claim_guest_chat(user["id"], hash_token(guest_token), str(pending["claim"]))

    response = _redirect_after_login(settings)
    _delete_cookie(response, settings, OAUTH_COOKIE)
    _set_cookie(response, settings, SESSION_COOKIE, session_token, settings.session_ttl_seconds)
    return response


async def _claim_guest_chat(user_id: str, guest_hash: str, session_id: str) -> None:
    """Chuyển đoạn chat khách đang mở (bản ghi tạm do server giữ) vào tài khoản."""

    turns = await pop_transcript(guest_hash, session_id)
    if not turns:
        return
    first_message = turns[0]["user"]
    title = first_message[:40] + ("..." if len(first_message) > 40 else "")
    db = await open_db_session()
    try:
        async with db.begin():
            owned = await chat_repo.create_or_update_session(
                session=db, session_id=session_id, title=title, owner_user_id=user_id
            )
            if not owned:
                return
            for turn in turns:
                request_uuid = uuid.UUID(str(turn["request_id"]))
                created_at = _parse_time(turn.get("created_at"))
                await chat_repo.save_message(
                    session=db, session_id=session_id, role="user", content=turn["user"],
                    message_id=str(uuid.uuid5(request_uuid, "user")), created_at=created_at,
                )
                await chat_repo.save_message(
                    session=db, session_id=session_id, role="assistant", content=turn["assistant"],
                    message_id=str(uuid.uuid5(request_uuid, "assistant")),
                    sources=turn.get("sources") or None, metadata=turn.get("metadata") or None,
                    # Lệch 1 ms để câu trả lời luôn đứng sau câu hỏi khi sắp xếp.
                    created_at=created_at + timedelta(milliseconds=1) if created_at else None,
                )
    except Exception as exc:
        logger.warning("Guest chat claim failed: error_type=%s", exc.__class__.__name__)
    finally:
        await db.close()


def _parse_time(value) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
