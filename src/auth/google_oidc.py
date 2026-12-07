"""Luồng Google OpenID Connect phía server (Authorization Code + PKCE).

Bám theo tài liệu Google Identity "OpenID Connect – Server flow":
1. Tạo ``state`` chống giả mạo, ``nonce`` chống phát lại, PKCE S256.
2. Chuyển người dùng tới authorization endpoint của Google.
3. Đổi ``code`` lấy token tại token endpoint (kèm ``code_verifier``).
4. Xác minh ID token: chữ ký bằng khóa công khai của Google, ``aud``, ``iss``, ``exp``
   (thư viện ``google-auth``), sau đó so ``nonce`` với giá trị đã lưu.
Định danh người dùng ổn định là claim ``sub``; email chỉ dùng để hiển thị.
PKCE được dùng thêm cho client có secret theo khuyến nghị OAuth 2.0 Security BCP
(RFC 9700, mục 2.1.1); discovery document của Google công bố hỗ trợ ``S256``.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
from typing import Any
from urllib.parse import urlencode

import httpx
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token

from src.auth.config import AuthSettings

GOOGLE_AUTHORIZATION_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
GOOGLE_SCOPES = "openid email profile"
TOKEN_EXCHANGE_TIMEOUT_SECONDS = 10.0
# google-auth mặc định không cho lệch giờ (0 s): đồng hồ container chậm hơn Google chỉ
# vài trăm mili giây là ID token vừa cấp bị coi là "used too early" và đăng nhập thất bại.
# Chỉ nới ``iat``/``exp``; chữ ký, ``aud``, ``iss`` và ``nonce`` vẫn kiểm nghiêm ngặt.
ID_TOKEN_CLOCK_SKEW_SECONDS = 60

logger = logging.getLogger(__name__)


class GoogleAuthError(Exception):
    """Lỗi xác thực Google; ``code`` là mã ngắn an toàn để hiển thị cho client."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def build_authorization_url(
    settings: AuthSettings, *, state: str, nonce: str, code_challenge: str, redirect_uri: str
) -> str:
    params = {
        "client_id": settings.google_client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": GOOGLE_SCOPES,
        "state": state,
        "nonce": nonce,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "prompt": "select_account",
    }
    return f"{GOOGLE_AUTHORIZATION_ENDPOINT}?{urlencode(params)}"


async def exchange_code_for_tokens(
    settings: AuthSettings, *, code: str, code_verifier: str, redirect_uri: str
) -> dict[str, Any]:
    """Gọi token endpoint của Google; không log response vì chứa token.

    ``redirect_uri`` phải trùng đúng giá trị đã gửi ở bước authorization (RFC 6749, mục 4.1.3).
    """

    data = {
        "code": code,
        "client_id": settings.google_client_id,
        "client_secret": settings.google_client_secret,
        "redirect_uri": redirect_uri,
        "grant_type": "authorization_code",
        "code_verifier": code_verifier,
    }
    try:
        async with httpx.AsyncClient(timeout=TOKEN_EXCHANGE_TIMEOUT_SECONDS) as client:
            response = await client.post(GOOGLE_TOKEN_ENDPOINT, data=data)
    except httpx.HTTPError as exc:
        raise GoogleAuthError("token_exchange_failed") from exc
    if response.status_code != 200:
        raise GoogleAuthError("token_exchange_failed")
    try:
        payload = response.json()
    except ValueError as exc:
        raise GoogleAuthError("token_exchange_failed") from exc
    if not isinstance(payload, dict) or not payload.get("id_token"):
        raise GoogleAuthError("token_exchange_failed")
    return payload


def _verify_signature_and_claims(raw_id_token: str, client_id: str) -> dict[str, Any]:
    # verify_oauth2_token kiểm chữ ký (JWKS của Google), aud == client_id, exp và
    # iss thuộc {accounts.google.com, https://accounts.google.com}.
    return dict(
        google_id_token.verify_oauth2_token(
            raw_id_token,
            google_requests.Request(),
            client_id,
            clock_skew_in_seconds=ID_TOKEN_CLOCK_SKEW_SECONDS,
        )
    )


def _verification_failure_category(exc: Exception) -> str:
    message = str(exc).lower()
    for marker, category in (
        ("too early", "clock_early"),
        ("expired", "expired"),
        ("audience", "audience"),
        ("issuer", "issuer"),
        ("signature", "signature"),
    ):
        if marker in message:
            return category
    return "other"


async def verify_id_token(settings: AuthSettings, raw_id_token: str, *, expected_nonce: str) -> dict[str, Any]:
    try:
        claims = await asyncio.to_thread(_verify_signature_and_claims, raw_id_token, settings.google_client_id)
    except Exception as exc:
        # Thông điệp gốc của google-auth có thể chứa nguyên token, nên chỉ ghi nhóm lỗi.
        logger.warning(
            "ID token verification failed: error_type=%s category=%s",
            exc.__class__.__name__,
            _verification_failure_category(exc),
        )
        raise GoogleAuthError("invalid_id_token") from exc
    nonce = str(claims.get("nonce") or "")
    if not nonce or not hmac.compare_digest(nonce, expected_nonce):
        raise GoogleAuthError("invalid_nonce")
    if not claims.get("sub"):
        raise GoogleAuthError("invalid_id_token")
    # Ví dụ trong tài liệu Google có lúc biểu diễn email_verified dạng chuỗi "true".
    if claims.get("email") and str(claims.get("email_verified")).lower() != "true":
        raise GoogleAuthError("email_not_verified")
    return claims
