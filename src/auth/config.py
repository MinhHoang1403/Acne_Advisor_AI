"""Cấu hình xác thực đọc từ biến môi trường (.env).

Secret chỉ được đọc từ environment, không bao giờ log hay trả về client. Khi thiếu
``AUTH_SECRET_KEY`` hệ thống dùng khóa ngẫu nhiên theo process (chỉ phù hợp local):
cookie OAuth tạm và băm IP sẽ mất hiệu lực khi backend khởi động lại.
"""

from __future__ import annotations

import ipaddress
import logging
import os
import secrets
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

# Mạng Docker bridge mặc định; chỉ proxy trong dải này mới được tin header X-Real-IP.
DEFAULT_TRUSTED_PROXY_CIDRS = "172.16.0.0/12"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _parse_networks(raw: str) -> tuple[ipaddress._BaseNetwork, ...]:
    networks = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            networks.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            logger.warning("Ignoring invalid AUTH_TRUSTED_PROXY_CIDRS entry.")
    return tuple(networks)


@dataclass(frozen=True)
class AuthSettings:
    google_client_id: str
    google_client_secret: str
    # Danh sách redirect URI đã khai báo trong Google Cloud Console; phần tử đầu là mặc định.
    # Nhiều URI cho phép đăng nhập cả ở localhost lẫn domain công khai (Cloudflare Tunnel).
    google_redirect_uris: tuple[str, ...]
    secret_key: bytes
    secret_key_configured: bool
    cookie_secure: bool
    session_ttl_seconds: int
    oauth_state_ttl_seconds: int
    post_login_redirect: str
    # Tắt (false) chỉ dành cho máy cá nhân: khách hỏi không giới hạn, không đếm theo cookie/IP.
    guest_limits_enabled: bool
    guest_question_limit: int
    guest_ip_daily_limit: int
    guest_transcript_ttl_seconds: int
    # Email Google của admin chính (chữ thường); rỗng = không có admin nào.
    admin_owner_email: str
    trusted_proxy_networks: tuple[ipaddress._BaseNetwork, ...]
    public_origins: tuple[str, ...]
    # Tài khoản riêng (tên đăng nhập + mật khẩu). Tắt local_auth_enabled là tắt cả đăng
    # nhập, đăng ký và khôi phục; tắt local_signup_enabled chỉ chặn tạo tài khoản mới.
    local_auth_enabled: bool = True
    local_signup_enabled: bool = True
    local_signup_ip_daily_limit: int = 5
    # Kiểm tra mật khẩu đã lộ qua Have I Been Pwned (k-anonymity) khi đặt/đổi mật khẩu.
    pwned_passwords_check: bool = True

    @property
    def google_redirect_uri(self) -> str:
        """Redirect URI mặc định (phần tử đầu); rỗng khi chưa cấu hình."""
        return self.google_redirect_uris[0] if self.google_redirect_uris else ""

    @property
    def signup_available(self) -> bool:
        return self.local_auth_enabled and self.local_signup_enabled

    @property
    def google_configured(self) -> bool:
        return bool(self.google_client_id and self.google_client_secret and self.google_redirect_uri)

    def redirect_uri_for_host(self, host: Optional[str]) -> str:
        """Chọn redirect URI cùng host với request (so cả cổng); không khớp thì dùng mặc định.

        ``Host`` do client gửi nên chỉ được dùng để chọn trong danh sách đã khai báo,
        không bao giờ ghép thành URI mới (tránh open redirect).
        """

        wanted = (host or "").strip().lower()
        for uri in self.google_redirect_uris:
            if urlsplit(uri).netloc.lower() == wanted:
                return uri
        return self.google_redirect_uri

    def is_allowed_redirect_uri(self, uri: Optional[str]) -> bool:
        return bool(uri) and uri in self.google_redirect_uris

    def cookie_name(self, base: str) -> str:
        # Tiền tố __Host- buộc trình duyệt chỉ nhận cookie Secure, Path=/ và không có Domain.
        return f"__Host-{base}" if self.cookie_secure else base


@lru_cache(maxsize=1)
def get_auth_settings() -> AuthSettings:
    raw_secret = os.getenv("AUTH_SECRET_KEY", "").strip()
    if len(raw_secret) < 32:
        if raw_secret:
            logger.warning("AUTH_SECRET_KEY is shorter than 32 characters; using a per-process key.")
        else:
            logger.warning("AUTH_SECRET_KEY is not set; using a per-process key (local only).")
        secret = secrets.token_bytes(32)
        configured = False
    else:
        secret = raw_secret.encode("utf-8")
        configured = True

    origins = tuple(
        origin.strip().rstrip("/")
        for origin in os.getenv("AUTH_PUBLIC_ORIGINS", "").split(",")
        if origin.strip() and origin.strip() != "*"
    )
    return AuthSettings(
        google_client_id=os.getenv("GOOGLE_OAUTH_CLIENT_ID", "").strip(),
        google_client_secret=os.getenv("GOOGLE_OAUTH_CLIENT_SECRET", "").strip(),
        google_redirect_uris=_parse_redirect_uris(
            os.getenv("GOOGLE_OAUTH_REDIRECT_URI", ""), os.getenv("GOOGLE_OAUTH_REDIRECT_URIS", "")
        ),
        secret_key=secret,
        secret_key_configured=configured,
        cookie_secure=_env_bool("AUTH_COOKIE_SECURE", True),
        session_ttl_seconds=_env_int("AUTH_SESSION_TTL_HOURS", 168, 1, 24 * 90) * 3600,
        oauth_state_ttl_seconds=600,
        post_login_redirect=_safe_relative_path(os.getenv("AUTH_POST_LOGIN_REDIRECT", "/")),
        guest_limits_enabled=_env_bool("GUEST_LIMITS_ENABLED", True),
        guest_question_limit=_env_int("GUEST_QUESTION_LIMIT", 3, 0, 100),
        guest_ip_daily_limit=_env_int("GUEST_IP_DAILY_LIMIT", 20, 0, 10_000),
        admin_owner_email=os.getenv("ADMIN_OWNER_EMAIL", "").strip().casefold(),
        guest_transcript_ttl_seconds=_env_int("GUEST_TRANSCRIPT_TTL_SECONDS", 7200, 60, 86_400),
        trusted_proxy_networks=_parse_networks(
            os.getenv("AUTH_TRUSTED_PROXY_CIDRS", DEFAULT_TRUSTED_PROXY_CIDRS)
        ),
        public_origins=origins,
        local_auth_enabled=_env_bool("LOCAL_AUTH_ENABLED", True),
        local_signup_enabled=_env_bool("LOCAL_SIGNUP_ENABLED", True),
        local_signup_ip_daily_limit=_env_int("LOCAL_SIGNUP_IP_DAILY_LIMIT", 5, 0, 1000),
        pwned_passwords_check=_env_bool("PWNED_PASSWORDS_CHECK", True),
    )


def _parse_redirect_uris(primary: str, extra: str) -> tuple[str, ...]:
    """Gộp URI mặc định và danh sách phụ (cách nhau dấu phẩy), bỏ trùng, giữ thứ tự.

    Chỉ nhận URL tuyệt đối ``http``/``https``; việc bắt buộc HTTPS cho domain công khai
    do Google kiểm khi khai báo URI trong Cloud Console.
    """

    uris: list[str] = []
    for raw in [primary, *extra.split(",")]:
        uri = (raw or "").strip()
        if not uri or uri in uris:
            continue
        parts = urlsplit(uri)
        if not parts.netloc or parts.scheme not in {"http", "https"}:
            logger.warning("Ignoring invalid Google OAuth redirect URI entry.")
            continue
        uris.append(uri)
    return tuple(uris)


def _safe_relative_path(value: str) -> str:
    """Chỉ cho phép đường dẫn tương đối cùng origin để tránh open redirect."""

    value = (value or "/").strip()
    if not value.startswith("/") or value.startswith("//") or "\\" in value:
        return "/"
    return value
