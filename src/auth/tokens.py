"""Tiện ích mật mã cho phiên đăng nhập, cookie OAuth tạm và PKCE.

- Token phiên/khách là chuỗi ngẫu nhiên 256 bit (``secrets.token_urlsafe``); DB chỉ
  lưu SHA-256 của token nên lộ DB không đủ để giả mạo cookie.
- Cookie OAuth tạm (state/nonce/code_verifier) được ký HMAC-SHA256 và có hạn dùng.
- PKCE dùng phương thức S256 theo RFC 7636 mục 4.1–4.2.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any


def new_token() -> str:
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def keyed_hash(secret: bytes, value: str) -> str:
    """HMAC một giá trị nhạy cảm (ví dụ địa chỉ IP) để không lưu bản rõ."""

    return hmac.new(secret, value.encode("utf-8"), hashlib.sha256).hexdigest()


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def pkce_pair() -> tuple[str, str]:
    """Trả ``(code_verifier, code_challenge)`` với challenge = BASE64URL(SHA256(verifier))."""

    verifier = secrets.token_urlsafe(48)
    challenge = _b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
    return verifier, challenge


def sign_payload(secret: bytes, payload: dict[str, Any], ttl_seconds: int) -> str:
    body = dict(payload)
    body["exp"] = int(time.time()) + ttl_seconds
    encoded = _b64encode(json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    signature = _b64encode(hmac.new(secret, encoded.encode("ascii"), hashlib.sha256).digest())
    return f"{encoded}.{signature}"


def verify_payload(secret: bytes, value: str | None) -> dict[str, Any] | None:
    """Trả payload nếu chữ ký hợp lệ và chưa hết hạn; ngược lại trả ``None``."""

    if not value or value.count(".") != 1:
        return None
    encoded, signature = value.split(".", 1)
    expected = _b64encode(hmac.new(secret, encoded.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(signature, expected):
        return None
    try:
        payload = json.loads(_b64decode(encoded))
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict) or int(payload.get("exp", 0)) < int(time.time()):
        return None
    return payload
