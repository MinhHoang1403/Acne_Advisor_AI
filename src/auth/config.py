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
    google_redirect_uri: str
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

    @property
    def google_configured(self) -> bool:
        return bool(self.google_client_id and self.google_client_secret and self.google_redirect_uri)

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
        google_redirect_uri=os.getenv("GOOGLE_OAUTH_REDIRECT_URI", "").strip(),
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
    )


def _safe_relative_path(value: str) -> str:
    """Chỉ cho phép đường dẫn tương đối cùng origin để tránh open redirect."""

    value = (value or "/").strip()
    if not value.startswith("/") or value.startswith("//") or "\\" in value:
        return "/"
    return value
