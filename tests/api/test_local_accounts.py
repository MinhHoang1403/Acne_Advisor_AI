"""Kiểm thử tài khoản riêng: đăng ký, đăng nhập, giới hạn thử sai, khôi phục, quản trị.

Dùng lại môi trường của ``test_auth_and_ownership`` (SQLite, Google được mock). HIBP được
mock để test không gọi mạng; Argon2 dùng tham số nhỏ cho nhanh (hành vi không đổi).
"""

from __future__ import annotations

import re
import unicodedata
from datetime import timedelta

import pytest
from argon2 import PasswordHasher
from sqlalchemy import text

from tests.api.test_auth_and_ownership import auth_env, login, start_guest  # noqa: F401

STRONG_PASSWORD = "toi bi mun o tran va cam"
CODE_PATTERN = re.compile(r"^[0-9A-HJKMNP-TV-Z]{4}(-[0-9A-HJKMNP-TV-Z]{4}){4}$")


@pytest.fixture
async def local_env(auth_env, monkeypatch):  # noqa: F811
    from src.api import local_auth_routes
    from src.auth import passwords

    sessions = auth_env["sessions"]

    async def open_session():
        return sessions()

    monkeypatch.setattr(local_auth_routes, "open_db_session", open_session)
    monkeypatch.setattr(passwords, "_hasher", PasswordHasher(time_cost=1, memory_cost=8, parallelism=1))
    pwned = {"result": False, "seen": []}

    async def fake_pwned(password):
        pwned["seen"].append(password)
        return pwned["result"]

    monkeypatch.setattr(passwords, "is_pwned_password", fake_pwned)
    auth_env["pwned"] = pwned
    return auth_env


async def register(client, username="hoang.nguyen", password=STRONG_PASSWORD, **extra):
    return await client.post("/auth/register", json={"username": username, "password": password, **extra})


async def registered(env, username="hoang.nguyen", password=STRONG_PASSWORD):
    client = env["new_client"]()
    response = await register(client, username, password)
    assert response.status_code == 201, response.text
    return client, response.json()


async def _signed_in_google(env, sub):
    client = env["new_client"]()
    await login(env, client, sub)
    return client, (await client.get("/auth/me")).json()["user"]["id"]


def _reset_settings():
    from src.auth import config

    config.get_auth_settings.cache_clear()


# --- Đăng ký -----------------------------------------------------------------------------

async def test_register_signs_in_and_returns_a_one_time_recovery_code(local_env):
    client = local_env["new_client"]()
    response = await register(client, "Hoang.Nguyen", email="me@example.com")
    assert response.status_code == 201
    body = response.json()
    assert CODE_PATTERN.match(body["recovery_code"])
    assert response.headers["cache-control"] == "no-store"
    assert "acne_session" in response.headers["set-cookie"]
    user = body["user"]
    assert user["auth_provider"] == "local" and user["username"] == "Hoang.Nguyen"
    assert user["display_name"] == "Hoang.Nguyen" and user["role"] == "user"
    assert "password_hash" not in response.text and "recovery_code_hash" not in response.text

    me = (await client.get("/auth/me")).json()
    assert me["authenticated"] and me["user"]["username"] == "Hoang.Nguyen"
    assert me["local_available"] and me["signup_available"] and me["google_available"]
    async with local_env["sessions"]() as session:
        row = (await session.execute(text("SELECT password_hash, recovery_code_hash, last_login_at FROM app_users"))).one()
    assert row[0].startswith("$argon2id$") and row[1].startswith("$argon2id$") and row[2]


@pytest.mark.parametrize(
    "username, reason",
    [("ab", None), ("a" * 33, None), ("-hoang", None), ("hoang.", None), ("a..b", None), ("hoàng", None),
     ("admin", "reserved"), ("Acne-Advisor", "reserved")],
)
async def test_register_rejects_invalid_usernames(local_env, username, reason):
    response = await register(local_env["new_client"](), username)
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["code"] == "invalid_username" and detail.get("reason") == reason


@pytest.mark.parametrize(
    "password, reason",
    [("ngan qua", "too_short"), ("x" * 129, "too_long"), ("hoang.nguyen", "too_short"),
     ("Hoang.Nguyen2026!", "context_word"), ("aaaaaaaaaaaaaaaa", "common"),
     ("1234567890123456", "common"), ("acne advisor ai", "context_word")],
)
async def test_register_rejects_weak_passwords_with_a_reason(local_env, password, reason):
    response = await register(local_env["new_client"](), password=password)
    assert response.status_code == 400
    assert response.json()["detail"] == {
        "code": "weak_password", "message": response.json()["detail"]["message"], "reason": reason,
    }


async def test_breached_password_is_rejected_and_hibp_outage_does_not_block(local_env):
    local_env["pwned"]["result"] = True
    response = await register(local_env["new_client"]())
    assert response.json()["detail"]["reason"] == "breached"
    # Chỉ mật khẩu đã chuẩn hoá được đưa vào hàm kiểm tra (hàm thật chỉ gửi 5 ký tự hex).
    assert local_env["pwned"]["seen"] == [STRONG_PASSWORD]

    local_env["pwned"]["result"] = None  # HIBP lỗi/timeout
    assert (await register(local_env["new_client"]())).status_code == 201


async def test_register_rejects_invalid_email_and_requires_csrf(local_env):
    assert (await register(local_env["new_client"](), email="khong-phai-email")).json()["detail"]["code"] == "invalid_email"
    client = local_env["new_client"]()
    client.headers.pop("X-Acne-CSRF")
    assert (await register(client)).status_code == 403


async def test_usernames_are_unique_ignoring_case(local_env):
    await registered(local_env, "Minh_Hoang")
    duplicate = await register(local_env["new_client"](), "minh_hoang")
    assert duplicate.status_code == 409 and duplicate.json()["detail"]["code"] == "username_taken"


async def test_signup_limit_per_ip_and_feature_flags(local_env, monkeypatch):
    monkeypatch.setenv("LOCAL_SIGNUP_IP_DAILY_LIMIT", "2")
    _reset_settings()
    await registered(local_env, "user-one")
    # Tên trùng không tiêu lượt của IP (rollback cùng transaction).
    assert (await register(local_env["new_client"](), "user-one")).status_code == 409
    await registered(local_env, "user-two")
    limited = await register(local_env["new_client"](), "user-three")
    assert limited.status_code == 429 and limited.json()["detail"]["code"] == "signup_limited"

    monkeypatch.setenv("LOCAL_SIGNUP_ENABLED", "false")
    _reset_settings()
    client = local_env["new_client"]()
    assert (await register(client, "user-four")).json()["detail"]["code"] == "signup_disabled"
    me = (await client.get("/auth/me")).json()
    assert me["local_available"] and not me["signup_available"]
    # Tắt đăng ký vẫn đăng nhập được.
    assert (await client.post("/auth/login", json={"username": "user-one", "password": STRONG_PASSWORD})).status_code == 200

    monkeypatch.setenv("LOCAL_AUTH_ENABLED", "false")
    _reset_settings()
    blocked = await client.post("/auth/login", json={"username": "user-one", "password": STRONG_PASSWORD})
    assert blocked.json()["detail"]["code"] == "local_auth_disabled"


async def test_registering_moves_the_open_guest_chat_into_the_account(local_env):
    client = local_env["new_client"]()
    await start_guest(client)
    await client.post("/chat", json={"session_id": "guest-open", "message": "Câu khách"})
    assert (await register(client, claim_session="guest-open")).status_code == 201
    assert [s["id"] for s in (await client.get("/chat/sessions")).json()] == ["guest-open"]


# --- Đăng nhập và giới hạn thử sai -------------------------------------------------------

async def test_login_failures_look_the_same_for_wrong_password_and_unknown_user(local_env):
    client, _ = await registered(local_env)
    await client.post("/auth/logout")
    wrong = await client.post("/auth/login", json={"username": "hoang.nguyen", "password": "sai mat khau roi nhe"})
    unknown = await client.post("/auth/login", json={"username": "khong-ton-tai", "password": "sai mat khau roi nhe"})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()

    ok = await client.post("/auth/login", json={"username": "HOANG.NGUYEN", "password": STRONG_PASSWORD})
    assert ok.status_code == 200 and ok.json()["user"]["username"] == "hoang.nguyen"
    assert (await client.get("/auth/me")).json()["authenticated"]


async def test_password_is_unicode_normalized(local_env):
    composed = unicodedata.normalize("NFC", "tôi bị mụn ở trán nhiều")
    decomposed = unicodedata.normalize("NFD", composed)
    assert composed != decomposed
    client, _ = await registered(local_env, password=composed)
    await client.post("/auth/logout")
    assert (await client.post("/auth/login", json={"username": "hoang.nguyen", "password": decomposed})).status_code == 200


async def test_login_is_throttled_per_account_even_for_unknown_names(local_env):
    from src.api import local_auth_routes

    client, _ = await registered(local_env)
    await client.post("/auth/logout")
    for _ in range(5):
        assert (await client.post("/auth/login", json={"username": "hoang.nguyen", "password": "x" * 16})).status_code == 401
    # Lần sai thứ 6 bắt đầu phải chờ; trong lúc chờ, cả mật khẩu đúng cũng bị 429.
    assert (await client.post("/auth/login", json={"username": "hoang.nguyen", "password": "x" * 16})).status_code == 401
    blocked = await client.post("/auth/login", json={"username": "hoang.nguyen", "password": STRONG_PASSWORD})
    assert blocked.status_code == 429 and int(blocked.headers["retry-after"]) > 0

    for _ in range(6):
        await client.post("/auth/login", json={"username": "ma-khong-co", "password": "x" * 16})
    assert (await client.post("/auth/login", json={"username": "ma-khong-co", "password": "x" * 16})).status_code == 429

    assert [local_auth_routes.failure_delay_seconds(n) for n in (5, 6, 7, 12, 200)] == [0, 30, 60, 1920, 3600]


async def test_successful_login_resets_the_failure_counter(local_env):
    client, _ = await registered(local_env)
    for _ in range(4):
        await client.post("/auth/login", json={"username": "hoang.nguyen", "password": "x" * 16})
    assert (await client.post("/auth/login", json={"username": "hoang.nguyen", "password": STRONG_PASSWORD})).status_code == 200
    async with local_env["sessions"]() as session:
        assert (await session.execute(text("SELECT count(*) FROM login_throttle"))).scalar_one() == 0


async def test_password_is_disabled_after_100_consecutive_failures(local_env):
    client, _ = await registered(local_env)
    from src.api import local_auth_routes
    from src.auth.config import get_auth_settings

    key = local_auth_routes._throttle_key(get_auth_settings(), "hoang.nguyen")
    async with local_env["sessions"]() as session:
        await session.execute(text("INSERT INTO login_throttle (key_hash, purpose, failures, updated_at) "
                                   "VALUES (:k, 'login', 99, now())"), {"k": key})
        await session.commit()
    await client.post("/auth/login", json={"username": "hoang.nguyen", "password": "x" * 16})
    async with local_env["sessions"]() as session:
        assert (await session.execute(text("SELECT password_disabled FROM app_users"))).scalar_one() in (1, True)
        await session.execute(text("DELETE FROM login_throttle"))
        await session.commit()
    # Mật khẩu đúng cũng không dùng được nữa, phản hồi vẫn là lỗi chung.
    denied = await client.post("/auth/login", json={"username": "hoang.nguyen", "password": STRONG_PASSWORD})
    assert denied.status_code == 401 and denied.json()["detail"]["code"] == "invalid_credentials"


# --- Khôi phục, đổi mật khẩu -------------------------------------------------------------

async def test_recovery_code_resets_password_revokes_sessions_and_is_single_use(local_env):
    client, body = await registered(local_env)
    code = body["recovery_code"]
    other = local_env["new_client"]()
    await other.post("/auth/login", json={"username": "hoang.nguyen", "password": STRONG_PASSWORD})

    new_password = "mat khau moi that dai va de nho"
    recovered = await local_env["new_client"]().post(
        "/auth/recover", json={"username": "hoang.nguyen", "code": code.lower().replace("-", " "), "new_password": new_password}
    )
    assert recovered.status_code == 200
    new_code = recovered.json()["recovery_code"]
    assert CODE_PATTERN.match(new_code) and new_code != code
    # Mọi phiên cũ bị huỷ; không tự đăng nhập.
    assert not (await client.get("/auth/me")).json()["authenticated"]
    assert not (await other.get("/auth/me")).json()["authenticated"]
    reused = await other.post("/auth/recover", json={"username": "hoang.nguyen", "code": code, "new_password": new_password + "x"})
    assert reused.status_code == 401 and reused.json()["detail"]["code"] == "invalid_recovery"

    assert (await other.post("/auth/login", json={"username": "hoang.nguyen", "password": STRONG_PASSWORD})).status_code == 401
    signed = await other.post("/auth/login", json={"username": "hoang.nguyen", "password": new_password})
    assert signed.json()["user"]["security_notice"].startswith("recovery_code|")
    # Thông báo chỉ hiện một lần.
    assert (await other.get("/auth/me")).json()["user"]["security_notice"] is None


async def test_recovery_checks_the_new_password_and_counts_wrong_codes(local_env):
    client, _ = await registered(local_env)
    weak = await client.post("/auth/recover", json={"username": "hoang.nguyen", "code": "AAAA", "new_password": "ngan"})
    assert weak.json()["detail"]["code"] == "weak_password"
    for _ in range(6):
        await client.post("/auth/recover", json={"username": "hoang.nguyen", "code": "AAAA-BBBB-CCCC-DDDD-EEEE",
                                                 "new_password": "mat khau moi that dai va de nho"})
    blocked = await client.post("/auth/recover", json={"username": "hoang.nguyen", "code": "AAAA-BBBB-CCCC-DDDD-EEEE",
                                                       "new_password": "mat khau moi that dai va de nho"})
    assert blocked.status_code == 429


async def test_change_password_needs_the_current_one_and_logs_out_other_devices(local_env):
    client, _ = await registered(local_env)
    other = local_env["new_client"]()
    await other.post("/auth/login", json={"username": "hoang.nguyen", "password": STRONG_PASSWORD})
    new_password = "mot cau mat khau moi rat dai"

    wrong = await client.post("/auth/password", json={"current_password": "x" * 16, "new_password": new_password})
    assert wrong.status_code == 401
    changed = await client.post("/auth/password", json={"current_password": STRONG_PASSWORD, "new_password": new_password})
    assert changed.status_code == 200
    assert (await client.get("/auth/me")).json()["authenticated"]
    assert not (await other.get("/auth/me")).json()["authenticated"]
    assert (await other.post("/auth/login", json={"username": "hoang.nguyen", "password": new_password})).status_code == 200


async def test_regenerating_the_recovery_code_invalidates_the_old_one(local_env):
    client, body = await registered(local_env)
    rotated = await client.post("/auth/recovery-code", json={"current_password": STRONG_PASSWORD})
    assert rotated.status_code == 200
    old = await local_env["new_client"]().post(
        "/auth/recover", json={"username": "hoang.nguyen", "code": body["recovery_code"], "new_password": "mat khau moi that dai va de nho"}
    )
    assert old.status_code == 401


async def test_google_accounts_cannot_use_local_password_endpoints(local_env):
    google, _ = await _signed_in_google(local_env, "alice")
    response = await google.post("/auth/recovery-code", json={"current_password": STRONG_PASSWORD})
    assert response.status_code == 403 and response.json()["detail"]["code"] == "local_account_required"
    assert (await google.patch("/auth/me", json={"email": "khac@example.com"})).json()["detail"]["code"] == "email_not_editable"


async def test_local_account_can_edit_its_optional_email(local_env):
    client, _ = await registered(local_env)
    assert (await client.patch("/auth/me", json={"email": "moi@example.com"})).json()["user"]["email"] == "moi@example.com"
    assert (await client.patch("/auth/me", json={"email": ""})).json()["user"]["email"] is None
    assert (await client.patch("/auth/me", json={"email": "sai"})).status_code == 400


# --- Phân quyền và trang quản trị --------------------------------------------------------

async def test_self_declared_owner_email_never_grants_admin(local_env):
    client = local_env["new_client"]()
    response = await register(client, "gia-mao", email="owner@example.com")
    assert response.json()["user"]["role"] == "user"
    assert (await client.get("/admin/users")).status_code == 403
    # Sửa tay cột role cũng không biến tài khoản riêng thành admin.
    async with local_env["sessions"]() as session:
        await session.execute(text("UPDATE app_users SET role = 'admin' WHERE username = 'gia-mao'"))
        await session.commit()
    assert (await client.get("/admin/users")).status_code == 403


async def test_admin_sees_local_accounts_like_google_accounts_but_cannot_promote_them(local_env):
    owner, _ = await _signed_in_google(local_env, "owner")
    _, body = await registered(local_env)
    local_id = body["user"]["id"]
    listing = await owner.get("/admin/users")
    assert listing.status_code == 200
    assert "password_hash" not in listing.text and "recovery_code_hash" not in listing.text
    local = next(user for user in listing.json() if user["id"] == local_id)
    assert local["auth_provider"] == "local" and local["username"] == "hoang.nguyen"
    assert local["role"] == "user" and local["last_login_at"] and local["password_disabled"] is False

    promote = await owner.put(f"/admin/users/{local_id}/role", json={"role": "admin"})
    assert promote.status_code == 403 and promote.json()["detail"]["code"] == "local_account_not_promotable"
    assert (await owner.delete(f"/admin/users/{local_id}")).status_code == 200


async def test_admin_reset_code_permissions_and_use(local_env):
    owner, owner_id = await _signed_in_google(local_env, "owner")
    admin, admin_id = await _signed_in_google(local_env, "helper")
    _, google_user_id = await _signed_in_google(local_env, "carol")
    await owner.put(f"/admin/users/{admin_id}/role", json={"role": "admin"})
    user_client, body = await registered(local_env)
    local_id = body["user"]["id"]

    assert (await user_client.post(f"/admin/users/{local_id}/reset-code")).status_code == 403
    assert (await owner.post(f"/admin/users/{owner_id}/reset-code")).status_code == 400
    assert (await owner.post(f"/admin/users/{google_user_id}/reset-code")).status_code == 404

    first = await owner.post(f"/admin/users/{local_id}/reset-code")
    assert first.status_code == 200 and first.headers["cache-control"] == "no-store"
    issued = await admin.post(f"/admin/users/{local_id}/reset-code")
    code = issued.json()["code"]
    assert CODE_PATTERN.match(code)
    listed = next(u for u in (await owner.get("/admin/users")).json() if u["id"] == local_id)
    assert listed["reset_code_expires_at"]

    new_password = "mat khau do admin ho tro dat lai"
    # Mã cấp trước đã bị mã sau thay thế.
    stale = await local_env["new_client"]().post(
        "/auth/recover", json={"username": "hoang.nguyen", "code": first.json()["code"], "new_password": new_password}
    )
    assert stale.status_code == 401
    used = await local_env["new_client"]().post(
        "/auth/recover", json={"username": "hoang.nguyen", "code": code, "new_password": new_password}
    )
    assert used.status_code == 200
    assert not (await user_client.get("/auth/me")).json()["authenticated"]
    signed = await user_client.post("/auth/login", json={"username": "hoang.nguyen", "password": new_password})
    assert signed.json()["user"]["security_notice"].startswith("admin_reset|")
    again = await local_env["new_client"]().post(
        "/auth/recover", json={"username": "hoang.nguyen", "code": code, "new_password": new_password + "x"}
    )
    assert again.status_code == 401


async def test_expired_admin_reset_code_is_rejected(local_env):
    owner, _ = await _signed_in_google(local_env, "owner")
    _, body = await registered(local_env)
    code = (await owner.post(f"/admin/users/{body['user']['id']}/reset-code")).json()["code"]
    from src.database.repositories import auth as auth_repo

    async with local_env["sessions"]() as session:
        await session.execute(
            text("UPDATE app_users SET admin_reset_expires_at = :t"), {"t": auth_repo.utc_now() - timedelta(minutes=1)}
        )
        await session.commit()
    expired = await local_env["new_client"]().post(
        "/auth/recover", json={"username": "hoang.nguyen", "code": code, "new_password": "mat khau moi that dai va de nho"}
    )
    assert expired.status_code == 401
