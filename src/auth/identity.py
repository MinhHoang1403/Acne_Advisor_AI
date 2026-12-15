"""Xác định người gọi API (tài khoản hoặc khách), chống CSRF và hạn mức câu hỏi khách.

- Người dùng đăng nhập được nhận diện bằng cookie phiên HttpOnly; DB lưu SHA-256 token.
- Khách phải có cookie khách do server cấp (qua ``GET /auth/me``) mới được chat; server
  đếm câu theo cookie đó và theo IP (băm HMAC) mỗi ngày để hạn chế lách bằng xóa cookie.
- CSRF: request thay đổi trạng thái phải có header ``X-Acne-CSRF`` (trình duyệt không
  cho trang khác origin tự gắn header này nếu CORS không cho phép) và ``Origin`` hợp lệ,
  theo OWASP CSRF Prevention Cheat Sheet (custom request header + verify Origin).
"""

from __future__ import annotations

import ipaddress
import logging
from dataclasses import dataclass
from typing import Literal, Optional

from fastapi import HTTPException, Request

from src.auth.config import AuthSettings, get_auth_settings
from src.auth.tokens import hash_token, keyed_hash
from src.database.repositories import auth as auth_repo

logger = logging.getLogger(__name__)

CSRF_HEADER = "x-acne-csrf"
SESSION_COOKIE = "acne_session"
GUEST_COOKIE = "acne_guest"
OAUTH_COOKIE = "acne_oauth"
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


@dataclass(frozen=True)
class Principal:
    kind: Literal["user", "guest"]
    user: Optional[dict] = None
    guest_hash: Optional[str] = None

    @property
    def user_id(self) -> Optional[str]:
        return self.user["id"] if self.user else None

    def signed_in_user(self) -> dict:
        """Bản ghi tài khoản đã đăng nhập (dùng sau ``require_user`` hoặc khi kind == "user")."""
        if not self.user:
            raise RuntimeError("Principal has no signed-in user.")
        return self.user

    def require_user_id(self) -> str:
        """``user_id`` của tài khoản đã đăng nhập."""
        return self.signed_in_user()["id"]

    def require_guest_hash(self) -> str:
        """Định danh khách (dùng khi kind == "guest")."""
        if self.guest_hash is None:
            raise RuntimeError("Principal has no guest identity.")
        return self.guest_hash

    @property
    def owner_key(self) -> str:
        """Khóa định danh dùng cho lock chống gửi trùng; không lộ ra client."""
        return f"user:{self.user_id}" if self.kind == "user" else f"guest:{self.guest_hash}"


@dataclass
class GuestReservation:
    guest_hash: str
    ip_hash: Optional[str]
    usage_day: str
    released: bool = False


async def open_db_session():
    """Tạo AsyncSession; tách thành hàm riêng để test thay bằng SQLite."""
    from src.database.connection import AsyncSessionLocal

    return AsyncSessionLocal()


def _service_unavailable() -> HTTPException:
    return HTTPException(
        status_code=503,
        detail={"code": "auth_unavailable", "message": "Dịch vụ xác thực tạm thời chưa sẵn sàng. Vui lòng thử lại sau."},
    )


def client_ip(request: Request, settings: AuthSettings) -> str:
    """Lấy IP client; chỉ tin ``X-Real-IP`` khi kết nối đến từ proxy tin cậy (Nginx)."""

    peer = request.client.host if request.client else ""
    try:
        peer_ip = ipaddress.ip_address(peer)
    except ValueError:
        return peer or "unknown"
    forwarded = request.headers.get("x-real-ip", "").strip()
    if forwarded and any(peer_ip in network for network in settings.trusted_proxy_networks):
        try:
            return str(ipaddress.ip_address(forwarded))
        except ValueError:
            return str(peer_ip)
    return str(peer_ip)


def _allowed_origins(request: Request, settings: AuthSettings) -> set[str]:
    from src.api.app import parse_cors_origins

    origins = set(parse_cors_origins()) | set(settings.public_origins)
    host = request.headers.get("host")
    if host:
        forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
        scheme = forwarded_proto or request.url.scheme
        origins.add(f"{scheme}://{host}")
    return origins


async def verify_csrf(request: Request) -> None:
    """Dependency cấp ứng dụng: chặn request thay đổi trạng thái thiếu dấu hiệu same-origin."""

    if request.method in SAFE_METHODS:
        return
    if request.headers.get(CSRF_HEADER) != "1":
        raise HTTPException(status_code=403, detail={"code": "csrf_failed", "message": "Yêu cầu không hợp lệ."})
    origin = request.headers.get("origin")
    if origin and origin.rstrip("/") not in _allowed_origins(request, get_auth_settings()):
        raise HTTPException(status_code=403, detail={"code": "csrf_failed", "message": "Yêu cầu không hợp lệ."})


async def load_principal(request: Request) -> Optional[Principal]:
    """Đọc cookie và tra DB; trả ``None`` nếu không có phiên/cookie khách hợp lệ."""

    settings = get_auth_settings()
    session_token = request.cookies.get(settings.cookie_name(SESSION_COOKIE))
    guest_token = request.cookies.get(settings.cookie_name(GUEST_COOKIE))
    if not session_token and not guest_token:
        return None
    db = await open_db_session()
    try:
        async with db.begin():
            if session_token:
                user = await auth_repo.get_user_by_session(db, hash_token(session_token))
                if user:
                    return Principal(kind="user", user=user)
            if guest_token:
                guest_hash = hash_token(guest_token)
                if await auth_repo.get_guest_question_count(db, guest_hash) is not None:
                    return Principal(kind="guest", guest_hash=guest_hash)
        return None
    except Exception as exc:
        logger.warning("Principal lookup failed: error_type=%s", exc.__class__.__name__)
        raise _service_unavailable() from exc
    finally:
        await db.close()


async def get_chat_principal(request: Request) -> Principal:
    """Dependency cho chat: tài khoản hoặc khách đã được cấp cookie."""

    principal = await load_principal(request)
    if principal is None:
        raise HTTPException(
            status_code=401,
            detail={"code": "guest_session_required", "message": "Vui lòng tải lại trang để bắt đầu phiên khách."},
        )
    return principal


async def require_user(request: Request) -> Principal:
    """Dependency cho lịch sử chat và hồ sơ: bắt buộc đã đăng nhập."""

    principal = await load_principal(request)
    if principal is None or principal.kind != "user":
        raise HTTPException(
            status_code=401,
            detail={"code": "login_required", "message": "Vui lòng đăng nhập để dùng chức năng này."},
        )
    return principal


Role = Literal["owner", "admin", "user"]


def user_role(user: Optional[dict], settings: Optional[AuthSettings] = None) -> Role:
    """Vai trò hiệu lực: admin chính theo email Google, admin phụ theo cột ``role`` (chỉ tài khoản Google)."""

    if not user:
        return "user"
    provider = user.get("auth_provider") or "google"
    if provider == "google":
        # Chỉ email Google (đã được Google xác minh) mới xác định admin chính. Email của tài
        # khoản riêng là tự khai, nếu so ở đây thì ai cũng tự nhận được quyền admin chính.
        owner_email = (settings or get_auth_settings()).admin_owner_email
        email = str(user.get("email") or "").strip().casefold()
        if owner_email and email == owner_email:
            return "owner"
        return "admin" if user.get("role") == "admin" else "user"
    # Tài khoản riêng chỉ có một yếu tố xác thực (mật khẩu) nên không bao giờ có quyền admin
    # (NIST SP 800-63B-4 §2.2: mức AAL2 cần hai yếu tố), kể cả nếu cột role bị sửa tay.
    return "user"


def _forbidden() -> HTTPException:
    return HTTPException(
        status_code=403,
        detail={"code": "admin_required", "message": "Bạn không có quyền dùng chức năng quản trị này."},
    )


async def require_admin(request: Request) -> Principal:
    """Dependency cho trang quản trị: admin chính hoặc admin phụ."""

    principal = await require_user(request)
    if user_role(principal.user) not in {"owner", "admin"}:
        raise _forbidden()
    return principal


# Provider chạy trên GPU của máy chủ (Ollama). Khi web mở ra Internet, một yêu cầu
# Qwen3 8B chiếm GPU khoảng 90–100 giây; nếu ai cũng chọn được thì người sau phải chờ
# rất lâu. Vì vậy chỉ admin được chọn trực tiếp; chuỗi dự phòng phía server
# (Gemini chính → Gemini dự phòng → Ollama) vẫn giữ nguyên cho mọi người.
LOCAL_MODEL_PROVIDERS = frozenset({"ollama", "local"})


def can_use_local_models(principal: Optional[Principal]) -> bool:
    """Chỉ tài khoản admin chính hoặc admin phụ được chọn model cục bộ."""

    return bool(
        principal is not None
        and principal.kind == "user"
        and user_role(principal.user) in {"owner", "admin"}
    )


def ensure_model_allowed(principal: Optional[Principal], provider: Optional[str]) -> None:
    """Chặn ở server việc tự gửi ``llm_provider`` cục bộ khi không phải admin."""

    if str(provider or "").strip().lower() in LOCAL_MODEL_PROVIDERS and not can_use_local_models(principal):
        raise HTTPException(
            status_code=403,
            detail={"code": "model_not_allowed", "message": "Model này chỉ dành cho quản trị viên."},
        )


async def get_optional_principal(request: Request) -> Optional[Principal]:
    """Người gọi nếu có cookie hợp lệ; ``None`` khi chưa có hoặc DB tạm lỗi (không chặn request)."""

    try:
        return await load_principal(request)
    except HTTPException:
        return None


async def require_owner(request: Request) -> Principal:
    """Dependency cho thao tác chỉ admin chính được làm (bổ nhiệm / gỡ admin phụ)."""

    principal = await require_user(request)
    if user_role(principal.user) != "owner":
        raise _forbidden()
    return principal


def guest_limit_exceeded() -> HTTPException:
    limit = get_auth_settings().guest_question_limit
    return HTTPException(
        status_code=403,
        detail={
            "code": "guest_limit_reached",
            "message": f"Bạn đã dùng hết {limit} câu hỏi dành cho khách. Vui lòng đăng nhập hoặc tạo tài khoản để tiếp tục.",
        },
    )


async def reserve_guest_question(principal: Principal, request: Request) -> Optional[GuestReservation]:
    """Giữ một lượt hỏi cho khách trước khi chạy Agent; người dùng đăng nhập không bị giới hạn."""

    if principal.kind != "guest" or not principal.guest_hash:
        return None
    settings = get_auth_settings()
    if not settings.guest_limits_enabled:
        return None
    if settings.guest_question_limit <= 0:
        raise guest_limit_exceeded()
    ip_hash = None
    if settings.guest_ip_daily_limit > 0:
        ip_hash = keyed_hash(settings.secret_key, client_ip(request, settings))
    usage_day = auth_repo.utc_now().date().isoformat()

    db = await open_db_session()
    try:
        async with db.begin():
            used = await auth_repo.reserve_guest_question(db, principal.guest_hash, settings.guest_question_limit)
            if used is None:
                raise guest_limit_exceeded()
            if ip_hash and not await auth_repo.reserve_ip_question(
                db, ip_hash, usage_day, settings.guest_ip_daily_limit
            ):
                # Rollback cả transaction nên lượt của cookie không bị trừ oan.
                raise guest_limit_exceeded()
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Guest quota reservation failed: error_type=%s", exc.__class__.__name__)
        raise _service_unavailable() from exc
    finally:
        await db.close()
    return GuestReservation(guest_hash=principal.guest_hash, ip_hash=ip_hash, usage_day=usage_day)


async def release_guest_question(reservation: Optional[GuestReservation]) -> None:
    """Hoàn lượt khi lượt chat không tạo được câu trả lời (lỗi, hủy). Idempotent."""

    if reservation is None or reservation.released:
        return
    reservation.released = True
    db = await open_db_session()
    try:
        async with db.begin():
            await auth_repo.release_guest_question(db, reservation.guest_hash)
            if reservation.ip_hash:
                await auth_repo.release_ip_question(db, reservation.ip_hash, reservation.usage_day)
    except Exception as exc:
        logger.warning("Guest quota release failed: error_type=%s", exc.__class__.__name__)
    finally:
        await db.close()

