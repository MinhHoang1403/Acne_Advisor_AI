"""Kiểm thử đăng nhập Google (mock), phân quyền đoạn chat và giới hạn câu hỏi của khách."""

from __future__ import annotations

import asyncio
import importlib
import uuid
from urllib.parse import parse_qs, urlparse

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from tests.api.chat_db import create_test_database

api = importlib.import_module("src.api.app")
chat_routes = importlib.import_module("src.api.chat_routes")
CSRF = {"X-Acne-CSRF": "1"}


class FakeRedis:
    def __init__(self):
        self.lists: dict[str, list[str]] = {}

    async def rpush(self, key, value):
        self.lists.setdefault(key, []).append(value)

    async def ltrim(self, key, start, end):
        return None

    async def expire(self, key, seconds):
        return None

    async def lrange(self, key, start, end):
        return list(self.lists.get(key, []))

    async def delete(self, key):
        self.lists.pop(key, None)


@pytest.fixture
async def auth_env(real_auth, monkeypatch, tmp_path):
    from src.auth import config, google_oidc, guest_transcript, identity
    from src.api import admin_routes, auth_routes

    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_ID", "client-id.apps.googleusercontent.com")
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_SECRET", "test-secret")
    monkeypatch.setenv("GOOGLE_OAUTH_REDIRECT_URI", "http://test/auth/google/callback")
    monkeypatch.setenv("AUTH_SECRET_KEY", "x" * 48)
    monkeypatch.setenv("AUTH_COOKIE_SECURE", "false")
    monkeypatch.setenv("GUEST_LIMITS_ENABLED", "true")
    monkeypatch.setenv("ADMIN_OWNER_EMAIL", "Owner@Example.com")
    monkeypatch.setenv("GUEST_QUESTION_LIMIT", "3")
    monkeypatch.setenv("GUEST_IP_DAILY_LIMIT", "20")
    monkeypatch.setenv("OBSERVABILITY_ENABLED", "false")
    config.get_auth_settings.cache_clear()

    engine, sessions = await create_test_database(str(tmp_path / "auth.sqlite"))

    async def open_session():
        return sessions()

    monkeypatch.setattr(identity, "open_db_session", open_session)
    monkeypatch.setattr(auth_routes, "open_db_session", open_session)
    monkeypatch.setattr(admin_routes, "open_db_session", open_session)
    monkeypatch.setattr(chat_routes, "_get_db_session", open_session)

    redis = FakeRedis()

    async def fake_redis():
        return redis

    monkeypatch.setattr(guest_transcript, "_redis", fake_redis)

    calls: list[dict] = []

    async def agent(**kwargs):
        calls.append(kwargs)
        return {"answer": f"Answer {len(calls)}", "actual_provider": "system", "sources": [], "is_in_domain": False}

    monkeypatch.setattr(chat_routes, "run_clinical_agent", agent)

    # Mock Google: token endpoint trả id_token, còn bước xác minh chữ ký trả claims
    # với nonce lấy từ authorization URL (hoặc nonce sai khi test yêu cầu).
    state = {"nonce_override": None, "verify_error": None, "nonces": {}, "exchange_redirect_uris": []}

    async def fake_exchange(settings, *, code, code_verifier, redirect_uri):
        assert code_verifier
        state["exchange_redirect_uris"].append(redirect_uri)
        return {"id_token": f"token-{code}"}

    def fake_verify(raw_id_token, client_id):
        assert client_id == "client-id.apps.googleusercontent.com"
        if state["verify_error"]:
            raise ValueError("bad signature")
        sub = raw_id_token.removeprefix("token-")
        return {
            "sub": sub,
            "email": f"{sub}@example.com",
            "email_verified": True,
            "name": f"Name {sub}",
            "picture": "https://example.com/a.png",
            "nonce": state["nonce_override"] or state["nonces"][sub],
        }

    monkeypatch.setattr(google_oidc, "exchange_code_for_tokens", fake_exchange)
    monkeypatch.setattr(google_oidc, "_verify_signature_and_claims", fake_verify)

    clients: list[AsyncClient] = []

    def new_client() -> AsyncClient:
        client = AsyncClient(transport=ASGITransport(app=api.app), base_url="http://test", headers=CSRF)
        clients.append(client)
        return client

    try:
        yield {"new_client": new_client, "sessions": sessions, "calls": calls, "google": state, "redis": redis}
    finally:
        for client in clients:
            await client.aclose()
        await engine.dispose()
        config.get_auth_settings.cache_clear()


async def login(env, client: AsyncClient, sub: str, claim_session: str | None = None):
    params = {"claim_session": claim_session} if claim_session else {}
    start = await client.get("/auth/google/login", params=params)
    assert start.status_code == 303
    query = parse_qs(urlparse(start.headers["location"]).query)
    assert query["code_challenge_method"] == ["S256"]
    env["google"]["nonces"][sub] = query["nonce"][0]
    return await client.get("/auth/google/callback", params={"code": sub, "state": query["state"][0]})


async def start_guest(client: AsyncClient) -> dict:
    me = await client.get("/auth/me")
    assert me.status_code == 200
    return me.json()


# --- OAuth callback -------------------------------------------------------------------

async def test_google_login_creates_session_and_logout_ends_it(auth_env):
    client = auth_env["new_client"]()
    callback = await login(auth_env, client, "alice")
    assert callback.status_code == 303
    assert callback.headers["location"] == "/"
    set_cookie = callback.headers.get_list("set-cookie")
    session_cookie = next(c for c in set_cookie if c.startswith("acne_session="))
    assert "HttpOnly" in session_cookie and "samesite=lax" in session_cookie.lower()

    me = (await client.get("/auth/me")).json()
    assert me["authenticated"] is True
    assert me["user"]["display_name"] == "Name alice"
    assert "google_sub" not in me["user"]

    assert (await client.post("/auth/logout")).status_code == 200
    me_after = (await client.get("/auth/me")).json()
    assert me_after["authenticated"] is False
    async with auth_env["sessions"]() as session:
        assert (await session.execute(text("SELECT count(*) FROM auth_sessions"))).scalar_one() == 0


@pytest.mark.parametrize(
    ("scenario", "expected_error"),
    [("bad_state", "invalid_state"), ("bad_nonce", "invalid_nonce"), ("bad_token", "invalid_id_token"), ("denied", "access_denied")],
)
async def test_google_callback_rejects_forged_or_invalid_responses(auth_env, scenario, expected_error):
    client = auth_env["new_client"]()
    start = await client.get("/auth/google/login")
    query = parse_qs(urlparse(start.headers["location"]).query)
    auth_env["google"]["nonces"]["mallory"] = query["nonce"][0]
    params = {"code": "mallory", "state": query["state"][0]}
    if scenario == "bad_state":
        params["state"] = "forged-state"
    elif scenario == "bad_nonce":
        auth_env["google"]["nonce_override"] = "replayed-nonce"
    elif scenario == "bad_token":
        auth_env["google"]["verify_error"] = True
    elif scenario == "denied":
        params = {"error": "access_denied", "state": query["state"][0]}

    callback = await client.get("/auth/google/callback", params=params)
    assert callback.status_code == 303
    assert callback.headers["location"] == f"/?login_error={expected_error}"
    assert not any(c.startswith("acne_session=") for c in callback.headers.get_list("set-cookie"))
    assert (await client.get("/auth/me")).json()["authenticated"] is False


async def test_callback_without_the_browser_state_cookie_is_rejected(auth_env):
    attacker = auth_env["new_client"]()
    victim = auth_env["new_client"]()
    start = await attacker.get("/auth/google/login")
    query = parse_qs(urlparse(start.headers["location"]).query)
    # Login CSRF: kẻ tấn công đưa link callback của mình cho trình duyệt nạn nhân.
    callback = await victim.get("/auth/google/callback", params={"code": "attacker", "state": query["state"][0]})
    assert callback.headers["location"] == "/?login_error=invalid_state"


async def test_secure_mode_uses_host_prefixed_secure_cookies(auth_env, monkeypatch):
    from src.auth import config

    monkeypatch.setenv("AUTH_COOKIE_SECURE", "true")
    config.get_auth_settings.cache_clear()
    client = auth_env["new_client"]()
    response = await client.get("/auth/me")
    cookie = response.headers["set-cookie"]
    assert cookie.startswith("__Host-acne_guest=")
    assert "Secure" in cookie and "HttpOnly" in cookie and "Path=/" in cookie


# --- Phân quyền giữa hai tài khoản ---------------------------------------------------

async def test_two_accounts_cannot_access_each_others_chats(auth_env):
    alice = auth_env["new_client"]()
    bob = auth_env["new_client"]()
    await login(auth_env, alice, "alice")
    await login(auth_env, bob, "bob")

    request_id = str(uuid.uuid4())
    first = await alice.post("/chat", json={"session_id": "alice-chat", "message": "Câu của Alice", "request_id": request_id})
    assert first.status_code == 200
    assert [s["id"] for s in (await alice.get("/chat/sessions")).json()] == ["alice-chat"]

    assert (await bob.get("/chat/sessions")).json() == []
    assert (await bob.get("/chat/sessions/alice-chat/messages")).status_code == 404
    assert (await bob.patch("/chat/sessions/alice-chat/rename", json={"title": "hacked"})).status_code == 404
    assert (await bob.patch("/chat/sessions/alice-chat/hide")).status_code == 404
    assert (await bob.post("/chat", json={"session_id": "alice-chat", "message": "chen vao"})).status_code == 404
    stream = await bob.post("/chat/stream", json={"session_id": "alice-chat", "message": "chen vao"})
    assert stream.status_code == 404
    replay = await bob.post("/chat", json={"session_id": "bob-chat", "message": "Câu của Alice", "request_id": request_id})
    assert replay.status_code == 409
    assert "Câu của Alice" not in replay.text
    deleted = await bob.delete("/chat/sessions")
    assert deleted.json()["deleted_sessions"] == 0

    messages = (await alice.get("/chat/sessions/alice-chat/messages")).json()
    assert [m["content"] for m in messages] == ["Câu của Alice", "Answer 1"]
    sessions = (await alice.get("/chat/sessions")).json()
    assert sessions[0]["title"] == "Câu của Alice" and sessions[0]["hidden"] is False


async def test_deleting_one_chat_removes_it_for_its_owner_only(auth_env):
    alice = auth_env["new_client"]()
    bob = auth_env["new_client"]()
    await login(auth_env, alice, "alice")
    await login(auth_env, bob, "bob")
    for session_id in ("keep-chat", "drop-chat"):
        reply = await alice.post("/chat", json={"session_id": session_id, "message": f"Câu {session_id}"})
        assert reply.status_code == 200

    assert (await bob.delete("/chat/sessions/drop-chat")).status_code == 404
    assert (await auth_env["new_client"]().delete("/chat/sessions/drop-chat")).status_code in (401, 403)

    deleted = await alice.delete("/chat/sessions/drop-chat")
    assert deleted.status_code == 200
    assert deleted.json() == {"ok": True, "session_id": "drop-chat", "deleted_messages": 2}
    assert (await alice.get("/chat/sessions/drop-chat/messages")).status_code == 404
    remaining = (await alice.get("/chat/sessions", params={"include_hidden": "true"})).json()
    assert [s["id"] for s in remaining] == ["keep-chat"]
    assert (await alice.delete("/chat/sessions/drop-chat")).status_code == 404


async def test_user_delete_only_removes_own_history(auth_env):
    alice = auth_env["new_client"]()
    bob = auth_env["new_client"]()
    await login(auth_env, alice, "alice")
    await login(auth_env, bob, "bob")
    await alice.post("/chat", json={"session_id": "a1", "message": "A"})
    await bob.post("/chat", json={"session_id": "b1", "message": "B"})
    assert (await alice.delete("/chat/sessions")).json()["deleted_sessions"] == 1
    assert [s["id"] for s in (await bob.get("/chat/sessions")).json()] == ["b1"]


async def test_history_and_profile_require_login(auth_env):
    guest = auth_env["new_client"]()
    await start_guest(guest)
    assert (await guest.get("/chat/sessions")).status_code == 401
    assert (await guest.patch("/auth/me", json={"display_name": "x"})).status_code == 401


async def test_profile_update_changes_only_the_caller(auth_env):
    alice = auth_env["new_client"]()
    bob = auth_env["new_client"]()
    await login(auth_env, alice, "alice")
    await login(auth_env, bob, "bob")
    updated = await alice.patch("/auth/me", json={"display_name": "  Alice   Mới  "})
    assert updated.status_code == 200
    assert updated.json()["user"]["display_name"] == "Alice Mới"
    assert (await alice.patch("/auth/me", json={"display_name": "   "})).status_code == 400
    assert (await bob.get("/auth/me")).json()["user"]["display_name"] == "Name bob"


async def test_profile_details_are_saved_partially_validated_and_clearable(auth_env):
    alice = auth_env["new_client"]()
    bob = auth_env["new_client"]()
    await login(auth_env, alice, "alice")
    await login(auth_env, bob, "bob")
    details = {
        "birth_date": "2001-04-14",
        "gender": "female",
        "skin_type": "combination",
        "interests": "  Chạy bộ,   đọc sách ",
        "bio": "Da dễ nổi mụn ẩn.\n\nĐang dùng BHA.",
    }
    saved = await alice.patch("/auth/me", json=details)
    assert saved.status_code == 200
    user = saved.json()["user"]
    assert user["birth_date"] == "2001-04-14"
    assert user["interests"] == "Chạy bộ, đọc sách"
    assert user["bio"] == "Da dễ nổi mụn ẩn.\n\nĐang dùng BHA."
    # Trường không gửi lên giữ nguyên; tên hiển thị không bị xoá khi chỉ sửa trường khác.
    assert user["display_name"] == "Name alice"

    me = (await alice.get("/auth/me")).json()["user"]
    assert me["skin_type"] == "combination" and me["gender"] == "female"
    assert (await bob.get("/auth/me")).json()["user"]["birth_date"] is None

    for invalid in (
        {"birth_date": "2999-01-01"},
        {"birth_date": "1800-01-01"},
        {"gender": "robot"},
        {"skin_type": "<script>"},
        {"interests": "x" * 301},
        {"display_name": None},
    ):
        assert (await alice.patch("/auth/me", json=invalid)).status_code in (400, 422), invalid

    cleared = (await alice.patch("/auth/me", json={"birth_date": None, "interests": "   "})).json()["user"]
    assert cleared["birth_date"] is None and cleared["interests"] is None
    assert cleared["skin_type"] == "combination"


# --- Chế độ khách ------------------------------------------------------------------

async def test_guest_is_blocked_on_the_fourth_question_and_nothing_is_persisted(auth_env):
    guest = auth_env["new_client"]()
    me = await start_guest(guest)
    assert me["guest"] == {"questions_used": 0, "question_limit": 3, "questions_remaining": 3}

    for index in range(3):
        response = await guest.post("/chat", json={"session_id": "g1", "message": f"Câu {index}"})
        assert response.status_code == 200
    fourth = await guest.post("/chat", json={"session_id": "g1", "message": "Câu 4"})
    assert fourth.status_code == 403
    assert fourth.json()["detail"]["code"] == "guest_limit_reached"
    stream = await guest.post("/chat/stream", json={"session_id": "g2", "message": "Câu 5"})
    assert stream.status_code == 403
    assert len(auth_env["calls"]) == 3
    assert (await guest.get("/auth/me")).json()["guest"]["questions_remaining"] == 0
    async with auth_env["sessions"]() as session:
        assert (await session.execute(text("SELECT count(*) FROM chat_sessions"))).scalar_one() == 0
        assert (await session.execute(text("SELECT count(*) FROM chat_messages"))).scalar_one() == 0


async def test_guest_limit_holds_under_concurrent_requests(auth_env):
    guest = auth_env["new_client"]()
    await start_guest(guest)
    responses = await asyncio.gather(
        *(guest.post("/chat", json={"session_id": f"c{index}", "message": "Câu"}) for index in range(6))
    )
    assert sorted(r.status_code for r in responses) == [200, 200, 200, 403, 403, 403]


async def test_chat_requires_a_server_issued_guest_cookie(auth_env):
    anonymous = auth_env["new_client"]()
    response = await anonymous.post("/chat", json={"message": "Câu"})
    assert response.status_code == 401
    forged = auth_env["new_client"]()
    forged.cookies.set("acne_guest", "made-up-token")
    assert (await forged.post("/chat", json={"message": "Câu"})).status_code == 401
    assert auth_env["calls"] == []


async def test_clearing_cookies_cannot_bypass_the_daily_ip_limit(auth_env, monkeypatch):
    from src.auth import config

    monkeypatch.setenv("GUEST_IP_DAILY_LIMIT", "4")
    config.get_auth_settings.cache_clear()
    first = auth_env["new_client"]()
    await start_guest(first)
    for _ in range(3):
        assert (await first.post("/chat", json={"message": "Câu"})).status_code == 200
    # Xóa cookie = khách mới, nhưng cùng IP nên chỉ còn 1 lượt trong ngày.
    second = auth_env["new_client"]()
    await start_guest(second)
    assert (await second.post("/chat", json={"message": "Câu"})).status_code == 200
    blocked = await second.post("/chat", json={"message": "Câu"})
    assert blocked.status_code == 403
    assert (await second.get("/auth/me")).json()["guest"]["questions_used"] == 1


async def test_failed_guest_turn_returns_the_question_to_the_quota(auth_env, monkeypatch):
    guest = auth_env["new_client"]()
    await start_guest(guest)

    async def broken_agent(**kwargs):
        raise RuntimeError("provider down")

    monkeypatch.setattr(chat_routes, "run_clinical_agent", broken_agent)
    assert (await guest.post("/chat", json={"message": "Câu"})).status_code == 500
    assert (await guest.get("/auth/me")).json()["guest"]["questions_used"] == 0


async def test_guest_limits_can_be_switched_off_for_a_personal_machine(auth_env, monkeypatch):
    from src.auth import config

    monkeypatch.setenv("GUEST_LIMITS_ENABLED", "false")
    monkeypatch.setenv("GUEST_IP_DAILY_LIMIT", "1")
    config.get_auth_settings.cache_clear()
    guest = auth_env["new_client"]()
    me = await start_guest(guest)
    assert me["guest"] is None
    for index in range(5):
        assert (await guest.post("/chat", json={"message": f"Câu {index}"})).status_code == 200
    assert len(auth_env["calls"]) == 5


async def test_logged_in_user_is_not_limited(auth_env):
    user = auth_env["new_client"]()
    await login(auth_env, user, "alice")
    for index in range(5):
        assert (await user.post("/chat", json={"session_id": "u1", "message": f"Câu {index}"})).status_code == 200


# --- Chuyển chat khách sang tài khoản ------------------------------------------------

async def test_open_guest_chat_moves_to_the_account_on_login(auth_env):
    client = auth_env["new_client"]()
    await start_guest(client)
    await client.post("/chat", json={"session_id": "guest-open", "message": "Câu khách 1"})
    await client.post("/chat", json={"session_id": "guest-open", "message": "Câu khách 2"})
    # Đoạn chat trước khi reload: không được yêu cầu chuyển nên không xuất hiện.
    await client.post("/chat", json={"session_id": "guest-before-reload", "message": "Câu cũ"})

    await login(auth_env, client, "alice", claim_session="guest-open")
    sessions = (await client.get("/chat/sessions")).json()
    assert [s["id"] for s in sessions] == ["guest-open"]
    messages = (await client.get("/chat/sessions/guest-open/messages")).json()
    assert [m["content"] for m in messages] == ["Câu khách 1", "Answer 1", "Câu khách 2", "Answer 2"]


async def test_another_browser_cannot_claim_a_guest_chat(auth_env):
    guest = auth_env["new_client"]()
    await start_guest(guest)
    await guest.post("/chat", json={"session_id": "guest-open", "message": "Riêng tư"})
    other = auth_env["new_client"]()
    await start_guest(other)
    await login(auth_env, other, "mallory", claim_session="guest-open")
    assert (await other.get("/chat/sessions")).json() == []


# --- CSRF -------------------------------------------------------------------------

async def test_state_changing_requests_require_csrf_header_and_known_origin(auth_env):
    client = auth_env["new_client"]()
    await login(auth_env, client, "alice")
    no_header = await client.post("/chat", json={"message": "Câu"}, headers={"X-Acne-CSRF": ""})
    assert no_header.status_code == 403
    evil_origin = await client.post("/chat", json={"message": "Câu"}, headers={"Origin": "https://evil.example"})
    assert evil_origin.status_code == 403
    same_origin = await client.post("/chat", json={"message": "Câu"}, headers={"Origin": "http://test"})
    assert same_origin.status_code == 200
    assert (await client.post("/auth/logout", headers={"X-Acne-CSRF": ""})).status_code == 403


# --- Quản trị tài khoản ----------------------------------------------------------------

async def _signed_in(env, sub: str) -> tuple[AsyncClient, str]:
    client = env["new_client"]()
    await login(env, client, sub)
    me = (await client.get("/auth/me")).json()
    return client, me["user"]["id"]


async def test_roles_follow_owner_email_and_admin_appointment(auth_env):
    owner, _ = await _signed_in(auth_env, "owner")
    assert (await owner.get("/auth/me")).json()["user"]["role"] == "owner"
    bob, bob_id = await _signed_in(auth_env, "bob")
    assert (await bob.get("/auth/me")).json()["user"]["role"] == "user"
    assert (await bob.get("/admin/users")).status_code == 403

    promoted = await owner.put(f"/admin/users/{bob_id}/role", json={"role": "admin"})
    assert promoted.status_code == 200 and promoted.json()["role"] == "admin"
    assert (await bob.get("/auth/me")).json()["user"]["role"] == "admin"
    listing = (await bob.get("/admin/users")).json()
    assert [u["role"] for u in listing] == ["owner", "admin"]


async def test_only_the_owner_appoints_and_nobody_touches_the_owner(auth_env):
    owner, owner_id = await _signed_in(auth_env, "owner")
    admin, admin_id = await _signed_in(auth_env, "admin")
    _, carol_id = await _signed_in(auth_env, "carol")
    await owner.put(f"/admin/users/{admin_id}/role", json={"role": "admin"})

    # Admin phụ không được bổ nhiệm, gỡ quyền hay đụng tới admin chính.
    assert (await admin.put(f"/admin/users/{carol_id}/role", json={"role": "admin"})).status_code == 403
    assert (await admin.put(f"/admin/users/{owner_id}/role", json={"role": "user"})).status_code == 403
    assert (await admin.delete(f"/admin/users/{owner_id}")).json()["detail"]["code"] == "owner_protected"
    # Admin chính cũng không tự hạ quyền hay tự xóa mình.
    assert (await owner.put(f"/admin/users/{owner_id}/role", json={"role": "user"})).status_code == 400
    assert (await owner.delete(f"/admin/users/{owner_id}")).status_code == 400
    # Admin phụ phải được gỡ quyền trước khi bị xóa, kể cả bởi admin chính.
    assert (await owner.delete(f"/admin/users/{admin_id}")).json()["detail"]["code"] == "admin_protected"
    assert (await owner.put(f"/admin/users/{admin_id}/role", json={"role": "user"})).status_code == 200
    assert (await owner.delete(f"/admin/users/{admin_id}")).status_code == 200


async def test_deleting_a_user_removes_chats_and_forces_a_new_login(auth_env):
    owner, _ = await _signed_in(auth_env, "owner")
    admin, admin_id = await _signed_in(auth_env, "admin")
    dave, dave_id = await _signed_in(auth_env, "dave")
    await owner.put(f"/admin/users/{admin_id}/role", json={"role": "admin"})
    await dave.post("/chat", json={"session_id": "d1", "message": "Câu của Dave"})
    assert (await dave.get("/chat/sessions")).json()

    assert (await admin.delete(f"/admin/users/{dave_id}")).status_code == 200
    # Cookie cũ mất hiệu lực: phải đăng nhập lại, và khi đăng nhập lại thì không còn chat cũ.
    assert (await dave.get("/chat/sessions")).status_code == 401
    await login(auth_env, dave, "dave")
    assert (await dave.get("/chat/sessions")).json() == []
    async with auth_env["sessions"]() as session:
        assert (await session.execute(text("SELECT count(*) FROM chat_messages"))).scalar_one() == 0


# --- Quản lý bộ tài liệu -------------------------------------------------------------

async def test_document_permissions_admins_add_only_owner_edits_and_deletes(auth_env, monkeypatch):
    from src.api import admin_routes

    queued: list[tuple[str, dict]] = []

    def fake_create_job(kind, **values):
        queued.append((kind, values))
        return {"id": "job", "kind": kind, "status": "queued"}

    monkeypatch.setattr(admin_routes.library, "create_job", fake_create_job)
    monkeypatch.setattr(admin_routes.library, "list_documents", lambda: {"active_build": {}, "documents": []})
    monkeypatch.setattr(admin_routes.library, "list_jobs", lambda: [])
    monkeypatch.setattr(admin_routes, "start_library_runner", lambda: None)

    owner, _ = await _signed_in(auth_env, "owner")
    admin, admin_id = await _signed_in(auth_env, "admin")
    user, _ = await _signed_in(auth_env, "erin")
    await owner.put(f"/admin/users/{admin_id}/role", json={"role": "admin"})
    upload = {"file": ("bp.txt", b"Benzoyl peroxide", "text/plain")}

    assert (await user.get("/admin/knowledge")).status_code == 403
    assert (await user.post("/admin/knowledge/documents", files=upload)).status_code == 403
    assert (await admin.get("/admin/knowledge")).json()["can_edit"] is False
    assert (await owner.get("/admin/knowledge")).json()["can_edit"] is True

    added = await admin.post("/admin/knowledge/documents", files=upload, data={"title": "BPO"})
    assert added.status_code == 202
    assert queued[-1][0] == "add" and queued[-1][1]["content"] == b"Benzoyl peroxide"
    # Admin phụ chỉ nạp thêm; sửa và xóa là quyền của admin chính.
    assert (await admin.patch("/admin/knowledge/documents/upload_x", data={"title": "Y"})).status_code == 403
    assert (await admin.delete("/admin/knowledge/documents/upload_x")).status_code == 403
    assert (await owner.patch("/admin/knowledge/documents/upload_x", data={"title": "Y"})).status_code == 202
    assert (await owner.delete("/admin/knowledge/documents/upload_x")).status_code == 202
    assert [kind for kind, _ in queued] == ["add", "update", "delete"]


async def test_library_errors_are_returned_with_stable_codes(auth_env, monkeypatch):
    from src.api import admin_routes
    from src.ingestion.library import LibraryError

    def protected(kind, **values):
        raise LibraryError(403, "document_protected", "Tài liệu gốc")

    monkeypatch.setattr(admin_routes.library, "create_job", protected)
    owner, _ = await _signed_in(auth_env, "owner")
    response = await owner.delete("/admin/knowledge/documents/acne_data_source")
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "document_protected"


# --- Deploy công khai: redirect URI theo domain, model cục bộ chỉ cho admin --------------

PUBLIC_CALLBACK = "https://acneadvisorai.example/api/auth/google/callback"


async def test_login_uses_the_redirect_uri_of_the_domain_being_visited(auth_env, monkeypatch):
    from src.auth import config

    monkeypatch.setenv("GOOGLE_OAUTH_REDIRECT_URIS", PUBLIC_CALLBACK)
    config.get_auth_settings.cache_clear()
    client = auth_env["new_client"]()

    public = await client.get("/auth/google/login", headers={"host": "acneadvisorai.example"})
    public_query = parse_qs(urlparse(public.headers["location"]).query)
    assert public_query["redirect_uri"] == [PUBLIC_CALLBACK]

    # Host lạ không được ghép thành redirect mới: luôn quay về URI mặc định đã khai báo.
    spoofed = await client.get("/auth/google/login", headers={"host": "evil.example"})
    spoofed_query = parse_qs(urlparse(spoofed.headers["location"]).query)
    assert spoofed_query["redirect_uri"] == ["http://test/auth/google/callback"]


async def test_callback_exchanges_the_code_with_the_same_redirect_uri(auth_env, monkeypatch):
    from src.auth import config

    monkeypatch.setenv("GOOGLE_OAUTH_REDIRECT_URIS", PUBLIC_CALLBACK)
    config.get_auth_settings.cache_clear()
    client = auth_env["new_client"]()
    client.headers["host"] = "acneadvisorai.example"

    response = await login(auth_env, client, "dana")
    assert response.status_code == 303
    assert "login_error" not in response.headers["location"]
    assert auth_env["google"]["exchange_redirect_uris"] == [PUBLIC_CALLBACK]


async def test_local_models_are_listed_and_usable_only_by_admins(auth_env, monkeypatch):
    async def fake_list_ollama_models(*args, **kwargs):
        return ["qwen3:8b"]

    monkeypatch.setattr("src.agent.llm.ollama_client.list_ollama_models", fake_list_ollama_models)
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:8b")
    ollama_request = {"session_id": "m1", "message": "Câu hỏi", "llm_provider": "ollama", "llm_model": "qwen3:8b"}

    guest = auth_env["new_client"]()
    await start_guest(guest)
    user, _ = await _signed_in(auth_env, "erin")
    owner, _ = await _signed_in(auth_env, "owner")

    def providers(response) -> set[str]:
        return {item["provider"] for item in response.json()["models"]}

    assert providers(await guest.get("/models")) == {"gemini"}
    assert providers(await user.get("/models")) == {"gemini"}
    assert "ollama" in providers(await owner.get("/models"))

    # Tự gửi llm_provider cục bộ qua API cũng bị chặn ở server, kể cả bí danh "local".
    for client in (guest, user):
        for path in ("/chat", "/chat/stream"):
            denied = await client.post(path, json=ollama_request)
            assert denied.status_code == 403
            assert denied.json()["detail"]["code"] == "model_not_allowed"
    local_alias = await user.post("/chat", json={**ollama_request, "llm_provider": "local"})
    assert local_alias.json()["detail"]["code"] == "model_not_allowed"

    allowed = await owner.post("/chat", json=ollama_request)
    assert allowed.status_code == 200
    assert auth_env["calls"][-1]["llm_provider"] == "ollama"
    # Khách bị từ chối không mất lượt hỏi.
    assert (await guest.get("/auth/me")).json()["guest"]["questions_used"] == 0


async def test_stream_logs_time_to_first_answer_token(auth_env, monkeypatch, caplog):
    """Luồng SSE ghi một dòng log TTFT; lượt không có mảnh trả lời (ví dụ cache) ghi "none"."""
    from src.agent.stream_events import emit_stream_delta

    async def streaming_agent(**kwargs):
        emit_stream_delta("Mụn ")
        emit_stream_delta("đầu đen")
        return {"answer": "Mụn đầu đen", "actual_provider": "system", "sources": [], "is_in_domain": False}

    guest = auth_env["new_client"]()
    await start_guest(guest)
    caplog.set_level("INFO", logger="src.api.chat_routes")

    monkeypatch.setattr(chat_routes, "run_clinical_agent", streaming_agent)
    streamed = await guest.post("/chat/stream", json={"session_id": "ttft-1", "message": "Mụn đầu đen?"})
    assert streamed.status_code == 200
    assert "event: delta" in streamed.text and "event: complete" in streamed.text

    timing_lines = [r.getMessage() for r in caplog.records if "Chat stream timing" in r.getMessage()]
    assert len(timing_lines) == 1
    first_token = timing_lines[0].split("first_answer_token_ms=")[1].split()[0]
    assert first_token.isdigit()

    async def cached_agent(**kwargs):
        return {"answer": "Từ cache", "actual_provider": "system", "sources": [], "is_in_domain": False}

    monkeypatch.setattr(chat_routes, "run_clinical_agent", cached_agent)
    caplog.clear()
    no_delta = await guest.post("/chat/stream", json={"session_id": "ttft-2", "message": "Câu khác"})
    assert no_delta.status_code == 200
    assert any("first_answer_token_ms=none" in r.getMessage() for r in caplog.records)


# --- Phản hồi 👍/👎 ---------------------------------------------------------------------

async def test_answer_feedback_is_saved_overwritten_and_shown_only_to_its_owner(auth_env, monkeypatch):
    import src.observability as observability

    scores = []
    monkeypatch.setattr(
        observability, "submit_evaluation_score", lambda request_id, name, value: scores.append((request_id, name, value)) or True
    )
    alice, _ = await _signed_in(auth_env, "alice")
    bob, _ = await _signed_in(auth_env, "bob")
    request_id = str(uuid.uuid4())
    assert (await alice.post("/chat", json={"session_id": "a-chat", "message": "Câu hỏi", "request_id": request_id})).status_code == 200

    first = await alice.post("/chat/feedback", json={"request_id": request_id, "rating": 1})
    assert first.status_code == 200 and first.json()["rating"] == 1
    second = await alice.post(
        "/chat/feedback", json={"request_id": request_id, "rating": -1, "comment": "  Thiếu liều dùng  "}
    )
    assert second.status_code == 200

    messages = (await alice.get("/chat/sessions/a-chat/messages")).json()
    assert [m.get("my_rating") for m in messages] == [None, -1]
    # Chỉ con số đi sang Langfuse, gắn đúng request; ghi chú không bao giờ được gửi.
    assert scores == [(request_id, "user_feedback", 1), (request_id, "user_feedback", -1)]

    assert (await bob.post("/chat/feedback", json={"request_id": request_id, "rating": 1})).status_code == 404
    unknown = await alice.post("/chat/feedback", json={"request_id": str(uuid.uuid4()), "rating": 1})
    assert unknown.status_code == 404
    assert (await alice.post("/chat/feedback", json={"request_id": "not-a-uuid", "rating": 1})).status_code == 404
    guest = auth_env["new_client"]()
    await start_guest(guest)
    assert (await guest.post("/chat/feedback", json={"request_id": request_id, "rating": 1})).status_code in (401, 403)


async def test_answer_feedback_validates_rating_and_comment_length(auth_env):
    alice, _ = await _signed_in(auth_env, "alice")
    request_id = str(uuid.uuid4())
    await alice.post("/chat", json={"session_id": "a-chat", "message": "Câu hỏi", "request_id": request_id})

    assert (await alice.post("/chat/feedback", json={"request_id": request_id, "rating": 0})).status_code == 422
    assert (await alice.post("/chat/feedback", json={"request_id": request_id, "rating": 2})).status_code == 422
    too_long = {"request_id": request_id, "rating": -1, "comment": "x" * 501}
    assert (await alice.post("/chat/feedback", json=too_long)).status_code == 422


async def test_deleting_a_chat_deletes_its_feedback_and_admin_sees_only_negative(auth_env):
    from sqlalchemy import text

    owner, _ = await _signed_in(auth_env, "owner")
    alice, _ = await _signed_in(auth_env, "alice")
    good, bad = str(uuid.uuid4()), str(uuid.uuid4())
    await alice.post("/chat", json={"session_id": "keep", "message": "Câu tốt", "request_id": good})
    await alice.post("/chat", json={"session_id": "drop", "message": "Câu kém", "request_id": bad})
    await alice.post("/chat/feedback", json={"request_id": good, "rating": 1})
    await alice.post("/chat/feedback", json={"request_id": bad, "rating": -1, "comment": "Sai nguồn"})

    assert (await alice.get("/admin/feedback")).status_code == 403
    listed = (await owner.get("/admin/feedback")).json()
    assert [(item["question"], item["comment"]) for item in listed] == [("Câu kém", "Sai nguồn")]
    assert "email" not in listed[0] and "user_id" not in listed[0]

    assert (await alice.delete("/chat/sessions/drop")).status_code == 200
    assert (await owner.get("/admin/feedback")).json() == []
    async with auth_env["sessions"]() as db:
        remaining = (await db.execute(text("SELECT request_id FROM answer_feedback"))).scalars().all()
    assert remaining == [good]
