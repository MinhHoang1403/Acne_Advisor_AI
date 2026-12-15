"""Luật tên đăng nhập, mật khẩu và mã khôi phục cho tài khoản riêng.

Căn cứ:
- NIST SP 800-63B-4 §3.1.1.2: mật khẩu một yếu tố ≥ 15 ký tự, cho phép ≥ 64 ký tự, nhận
  Unicode và chuẩn hoá NFC, không ép quy tắc ký tự, bắt buộc so với danh sách chặn (mật khẩu
  đã lộ, từ theo ngữ cảnh) và nêu lý do khi từ chối.
- NIST SP 800-63B-4 §4.2.1.1: mã khôi phục lưu sẵn có ≥ 64 bit ngẫu nhiên, lưu dạng băm.
- OWASP Password Storage Cheat Sheet: Argon2id; mặc định của ``argon2-cffi`` là hồ sơ bộ nhớ
  thấp của RFC 9106 (64 MiB, t=3, p=4), đo ~0,09 s/lần trên máy chủ dự án (< 1 s).
- RFC 8265 §3.3: so khớp tên đăng nhập sau khi chuyển chữ thường.
- Unicode UTS #39: chỉ nhận chữ Latin không dấu cho tên để tránh ký tự giả dạng.
- Have I Been Pwned Pwned Passwords API (k-anonymity): chỉ gửi 5 ký tự hex đầu của SHA-1.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import secrets
import unicodedata
import weakref
from functools import lru_cache
from typing import Optional

import httpx
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

logger = logging.getLogger(__name__)

USERNAME_MIN_CHARS = 3
USERNAME_MAX_CHARS = 32
PASSWORD_MIN_CHARS = 15
PASSWORD_MAX_CHARS = 128
# Chặn chuỗi quá dài ngay ở schema API, trước khi tốn CPU/RAM cho Argon2.
PASSWORD_INPUT_MAX_CHARS = 1024
EMAIL_MAX_CHARS = 254  # RFC 5321 §4.5.3.1.3 (đường dẫn ≤ 256 octet, trừ cặp < >)

# Chữ/số ở hai đầu; giữa có thể có một dấu . _ - nhưng không hai dấu liền nhau.
_USERNAME_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9]|[._-](?=[a-z0-9]))*$")
_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

# Tên dành riêng: chống mạo danh quản trị viên hoặc chính dịch vụ.
RESERVED_USERNAMES = frozenset({
    "admin", "administrator", "root", "system", "support", "moderator", "mod", "owner",
    "acne", "acneadvisor", "acne-advisor", "acne.advisor", "acneadvisorai", "acne-advisor-ai",
    "quantri", "quan-tri", "hotro", "ho-tro", "null", "undefined", "anonymous", "guest", "khach",
})

# Từ theo ngữ cảnh của dịch vụ (NIST: tên dịch vụ và biến thể không được làm mật khẩu).
_SERVICE_WORDS = ("acne", "acneadvisor", "acneadvisorai", "mụn", "mun", "trịmụn", "trimun")

# Bảng chữ Base32 của Crockford: bỏ I, L, O, U để khó nhầm khi chép tay.
_CODE_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
RECOVERY_CODE_CHARS = 20  # 20 × 5 bit = 100 bit ngẫu nhiên (NIST yêu cầu ≥ 64 bit)
_CODE_DECODE_MAP = str.maketrans({"I": "1", "L": "1", "O": "0"})

PWNED_RANGE_URL = "https://api.pwnedpasswords.com/range/{prefix}"
PWNED_TIMEOUT_SECONDS = 2.0

# Giới hạn số phép băm Argon2 chạy cùng lúc (mỗi phép ~64 MiB RAM) để đăng nhập dồn dập
# không làm cạn bộ nhớ backend.
_HASH_CONCURRENCY = 4


class CredentialError(ValueError):
    """Lỗi kiểm tra đầu vào; ``code`` là mã ngắn trả cho client."""

    def __init__(self, code: str, reason: Optional[str] = None):
        super().__init__(code)
        self.code = code
        self.reason = reason


# ---------------------------------------------------------------------------
# Tên đăng nhập, email
# ---------------------------------------------------------------------------

def normalize_username(raw: Optional[str]) -> tuple[str, str]:
    """Trả ``(tên hiển thị, tên chuẩn hoá)``; ném ``CredentialError`` nếu không hợp lệ."""

    display = (raw or "").strip()
    canonical = display.lower()
    if not USERNAME_MIN_CHARS <= len(canonical) <= USERNAME_MAX_CHARS or not _USERNAME_PATTERN.match(canonical):
        raise CredentialError("invalid_username")
    if canonical in RESERVED_USERNAMES:
        raise CredentialError("invalid_username", "reserved")
    return display, canonical


def canonical_username_or_none(raw: Optional[str]) -> Optional[str]:
    """Chuẩn hoá tên để tra cứu khi đăng nhập; tên sai định dạng trả ``None`` (không lỗi riêng)."""

    try:
        return normalize_username(raw)[1]
    except CredentialError:
        return None


def normalize_email(raw: Optional[str]) -> Optional[str]:
    """Email tự khai (không bắt buộc, chưa xác minh): chỉ kiểm cú pháp cơ bản."""

    value = (raw or "").strip()
    if not value:
        return None
    if len(value) > EMAIL_MAX_CHARS or not _EMAIL_PATTERN.match(value):
        raise CredentialError("invalid_email")
    return value


# ---------------------------------------------------------------------------
# Mật khẩu
# ---------------------------------------------------------------------------

def normalize_password(raw: str) -> str:
    """Chuẩn hoá NFC để "ệ" gõ bằng ký tự dựng sẵn hay tổ hợp đều là cùng một mật khẩu.

    Không cắt khoảng trắng: NIST chỉ cho phép (MAY), và cắt sẽ làm đổi mật khẩu người dùng chọn.
    """

    return unicodedata.normalize("NFC", raw or "")


def _compact(value: str) -> str:
    return "".join(value.casefold().split())


def _is_trivial_pattern(password: str) -> bool:
    """Một ký tự lặp lại, hoặc dãy ký tự liên tiếp tăng/giảm (vd 123456789012345)."""

    compact = _compact(password)
    if len(set(compact)) <= 1:
        return True
    steps = {ord(b) - ord(a) for a, b in zip(compact, compact[1:])}
    return steps <= {1, -9} or steps <= {-1, 9}


def password_problem(password: str, *, username: str = "", email: Optional[str] = None) -> Optional[str]:
    """Kiểm tra cục bộ (không gọi mạng); trả mã lý do hoặc ``None`` nếu đạt.

    So **toàn bộ** mật khẩu với từ theo ngữ cảnh như NIST yêu cầu, không so chuỗi con.
    """

    length = len(password)
    if length < PASSWORD_MIN_CHARS:
        return "too_short"
    if length > PASSWORD_MAX_CHARS:
        return "too_long"
    compact = _compact(password)
    context = {_compact(word) for word in _SERVICE_WORDS}
    if username:
        context.add(_compact(username))
    if email:
        context.add(_compact(email))
        context.add(_compact(email.split("@", 1)[0]))
    # Ghép từ ngữ cảnh với số đơn giản (vd "hoang.nguyen2026") vẫn bị coi là từ ngữ cảnh.
    stripped = compact.rstrip("0123456789!.@#")
    if compact in context or stripped in context:
        return "context_word"
    if _is_trivial_pattern(password):
        return "common"
    return None


async def is_pwned_password(password: str) -> Optional[bool]:
    """``True`` nếu mật khẩu có trong Pwned Passwords; ``None`` khi không kiểm được.

    Chỉ 5 ký tự hex đầu của SHA-1 rời khỏi server; ``Add-Padding`` làm mọi phản hồi có độ
    dài tương tự để người nghe lén không đoán được tiền tố.
    """

    digest = hashlib.sha1(password.encode("utf-8")).hexdigest().upper()  # noqa: S324 - giao thức HIBP dùng SHA-1
    prefix, suffix = digest[:5], digest[5:]
    try:
        async with httpx.AsyncClient(timeout=PWNED_TIMEOUT_SECONDS) as client:
            response = await client.get(
                PWNED_RANGE_URL.format(prefix=prefix),
                headers={"Add-Padding": "true", "User-Agent": "acne-advisor"},
            )
            response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("Pwned Passwords check unavailable: error_type=%s", exc.__class__.__name__)
        return None
    for line in response.text.splitlines():
        candidate, _, count = line.strip().partition(":")
        if candidate == suffix:
            # Dòng đệm có count = 0, không phải mật khẩu đã lộ.
            return count.strip() not in {"", "0"}
    return False


async def check_new_password(
    password: str, *, username: str = "", email: Optional[str] = None, check_pwned: bool = True
) -> None:
    """Kiểm tra mật khẩu mới (đã chuẩn hoá NFC); ném ``CredentialError("weak_password", lý do)``."""

    problem = password_problem(password, username=username, email=email)
    if problem:
        raise CredentialError("weak_password", problem)
    if check_pwned and await is_pwned_password(password):
        raise CredentialError("weak_password", "breached")


# ---------------------------------------------------------------------------
# Băm và xác minh (Argon2id)
# ---------------------------------------------------------------------------

_hasher = PasswordHasher()


_semaphores: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()


def _semaphore() -> asyncio.Semaphore:
    """Một semaphore cho mỗi event loop (semaphore asyncio không dùng chung giữa các loop)."""

    loop = asyncio.get_running_loop()
    semaphore = _semaphores.get(loop)
    if semaphore is None:
        semaphore = _semaphores[loop] = asyncio.Semaphore(_HASH_CONCURRENCY)
    return semaphore


async def hash_secret(secret: str) -> str:
    """Băm mật khẩu hoặc mã khôi phục; chạy ngoài event loop và giới hạn số phép băm song song."""

    async with _semaphore():
        return await asyncio.to_thread(_hasher.hash, secret)


async def verify_secret(stored_hash: Optional[str], secret: str) -> bool:
    """So sánh bằng hàm verify của thư viện (thời gian hằng).

    ``stored_hash`` rỗng (tài khoản không tồn tại) vẫn verify với một hash giả để thời gian
    phản hồi giống trường hợp có tài khoản (OWASP: không thoát sớm).
    """

    target = stored_hash or _dummy_hash()
    async with _semaphore():
        try:
            matched = await asyncio.to_thread(_hasher.verify, target, secret)
        except (VerificationError, InvalidHashError):
            matched = False
    return bool(matched and stored_hash)


def needs_rehash(stored_hash: str) -> bool:
    """Tham số Argon2 đã tăng so với lúc băm thì băm lại khi đăng nhập đúng (NIST/OWASP)."""

    try:
        return _hasher.check_needs_rehash(stored_hash)
    except InvalidHashError:
        return True


@lru_cache(maxsize=1)
def _dummy_hash() -> str:
    return _hasher.hash(secrets.token_urlsafe(24))


# ---------------------------------------------------------------------------
# Mã khôi phục / mã đặt lại
# ---------------------------------------------------------------------------

def new_recovery_code() -> str:
    """Mã 20 ký tự Base32 Crockford nhóm 4: ``XXXX-XXXX-XXXX-XXXX-XXXX``."""

    raw = "".join(secrets.choice(_CODE_ALPHABET) for _ in range(RECOVERY_CODE_CHARS))
    return "-".join(raw[index:index + 4] for index in range(0, RECOVERY_CODE_CHARS, 4))


def normalize_recovery_code(raw: Optional[str]) -> Optional[str]:
    """Bỏ gạch nối/khoảng trắng, chữ hoa, đổi I/L→1 và O→0 theo quy tắc giải mã Crockford.

    Trả ``None`` nếu sai định dạng. Dạng chuẩn hoá (không gạch nối) là chuỗi được băm.
    """

    value = "".join((raw or "").split()).replace("-", "").upper().translate(_CODE_DECODE_MAP)
    if len(value) != RECOVERY_CODE_CHARS or any(char not in _CODE_ALPHABET for char in value):
        return None
    return value
