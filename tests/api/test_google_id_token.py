"""Xác minh ID token Google bằng chữ ký RSA thật (không mock bước kiểm chữ ký).

Tái hiện lỗi đăng nhập thực tế: đồng hồ container chậm hơn Google vài trăm mili giây
khiến ID token vừa cấp có ``iat`` "trong tương lai" và bị google-auth từ chối.
"""

from __future__ import annotations

import time

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from google.auth import crypt
from google.auth import jwt as google_jwt
from google.oauth2 import id_token as google_id_token

from src.auth import google_oidc

CLIENT_ID = "test-client.apps.googleusercontent.com"
KEY_ID = "test-key"


@pytest.fixture
def signer(monkeypatch):
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_pem = private_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    public_pem = private_key.public_key().public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    # Thay JWKS của Google bằng khóa công khai thử nghiệm; mọi kiểm tra khác giữ nguyên.
    monkeypatch.setattr(google_id_token, "_fetch_certs", lambda request, url: {KEY_ID: public_pem})
    return crypt.RSASigner.from_string(private_pem, key_id=KEY_ID)


def _token(signer, *, issued_offset: int = 0, audience: str = CLIENT_ID) -> str:
    now = int(time.time()) + issued_offset
    payload = {
        "iss": "https://accounts.google.com",
        "aud": audience,
        "sub": "1234567890",
        "iat": now,
        "exp": now + 3600,
        "nonce": "n-1",
    }
    return google_jwt.encode(signer, payload).decode()


def test_token_issued_slightly_ahead_of_local_clock_is_accepted(signer):
    claims = google_oidc._verify_signature_and_claims(_token(signer, issued_offset=5), CLIENT_ID)
    assert claims["sub"] == "1234567890"


def test_clock_skew_only_relaxes_time_checks_not_audience(signer):
    with pytest.raises(ValueError, match="audience"):
        google_oidc._verify_signature_and_claims(_token(signer, audience="other-client"), CLIENT_ID)


def test_token_far_in_the_future_is_still_rejected(signer):
    future = google_oidc.ID_TOKEN_CLOCK_SKEW_SECONDS + 120
    with pytest.raises(ValueError, match="too early"):
        google_oidc._verify_signature_and_claims(_token(signer, issued_offset=future), CLIENT_ID)


def test_failure_category_never_echoes_the_token():
    raw_token = "eyJhbGciOi.eyJzdWIiOi.c2VjcmV0"
    category = google_oidc._verification_failure_category(
        ValueError(f"Wrong number of segments in token: {raw_token}")
    )
    assert category == "other"
    assert raw_token not in category
    early = ValueError("Token used too early, 1 < 2")
    assert google_oidc._verification_failure_category(early) == "clock_early"
