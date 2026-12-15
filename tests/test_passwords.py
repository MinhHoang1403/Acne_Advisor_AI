"""Kiểm thử đơn vị luật mật khẩu, mã khôi phục và giao thức k-anonymity của Pwned Passwords."""

from __future__ import annotations

import hashlib

import httpx
import pytest

from src.auth import passwords


_REAL_ASYNC_CLIENT = httpx.AsyncClient


def _mock_hibp(monkeypatch, handler):
    def factory(*args, **kwargs):
        return _REAL_ASYNC_CLIENT(*args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(passwords.httpx, "AsyncClient", factory)


async def test_pwned_check_sends_only_the_hash_prefix_with_padding(monkeypatch):
    digest = hashlib.sha1(b"correct horse battery staple").hexdigest().upper()
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["padding"] = request.headers.get("Add-Padding")
        return httpx.Response(200, text=f"0000000000000000000000000000000000A:0\r\n{digest[5:]}:42\r\n")

    _mock_hibp(monkeypatch, handler)
    assert await passwords.is_pwned_password("correct horse battery staple") is True
    assert seen["url"].endswith(f"/range/{digest[:5]}") and seen["padding"] == "true"
    assert "correct" not in seen["url"]


async def test_pwned_check_ignores_padding_rows_and_reports_outages(monkeypatch):
    digest = hashlib.sha1(b"mot cau mat khau rieng").hexdigest().upper()
    _mock_hibp(monkeypatch, lambda request: httpx.Response(200, text=f"{digest[5:]}:0"))
    assert await passwords.is_pwned_password("mot cau mat khau rieng") is False

    _mock_hibp(monkeypatch, lambda request: httpx.Response(503))
    assert await passwords.is_pwned_password("mot cau mat khau rieng") is None


def test_recovery_codes_have_100_bits_and_tolerate_typing_variants():
    code = passwords.new_recovery_code()
    assert len(code) == 24 and code.count("-") == 4
    raw = code.replace("-", "")
    assert passwords.normalize_recovery_code(code.lower().replace("-", " ")) == raw
    # Quy tắc giải mã Crockford: O→0, I/L→1.
    assert passwords.normalize_recovery_code("OOOO-IIII-LLLL-0000-1111") == "00001111111100001111"
    assert passwords.normalize_recovery_code("UUUU-0000-0000-0000-0000") is None
    assert passwords.normalize_recovery_code("ABCD") is None


@pytest.mark.parametrize(
    "password, expected",
    [("x" * 14, "too_short"), ("x" * 129, "too_long"), ("abcdefghijklmnopq", "common"),
     ("9876543210987654", "common"), ("mụn", "too_short"), ("cau mat khau du dai roi", None),
     ("😀" * 15, "common"), ("😀🌿" * 8, None)],
)
def test_password_rules(password, expected):
    assert passwords.password_problem(password, username="hoang") == expected


def test_context_words_cover_username_and_email():
    assert passwords.password_problem("Hoang.Nguyen.Dev", username="hoang.nguyen.dev") == "context_word"
    assert passwords.password_problem("someone.long@example.com", email="someone.long@example.com") == "context_word"


async def test_hash_and_verify_round_trip_and_unknown_user_takes_the_same_path():
    stored = await passwords.hash_secret("cau mat khau du dai roi")
    assert await passwords.verify_secret(stored, "cau mat khau du dai roi")
    assert not await passwords.verify_secret(stored, "cau mat khau khac han")
    assert not await passwords.verify_secret(None, "cau mat khau du dai roi")
    assert not passwords.needs_rehash(stored)
