# Đăng nhập (Google, tài khoản riêng) & phân quyền đoạn chat

Tài liệu mô tả cách Acne Advisor AI xác thực người dùng bằng Google (OpenID Connect) hoặc
tài khoản riêng (tên đăng nhập + mật khẩu, Mục 11),
cách cô lập lịch sử chat theo tài khoản, chế độ khách, vai trò quản trị và các bước cấu hình.

## 1. Hành vi sản phẩm

| Trạng thái | Hành vi |
| --- | --- |
| **Khách** (mặc định) | Hỏi tối đa `GUEST_QUESTION_LIMIT` câu (mặc định 3). Đoạn chat chỉ nằm trong bộ nhớ trình duyệt: **reload là mất**, không lưu PostgreSQL. Cuối sidebar có nút **Đăng nhập** và số câu còn lại. |
| **Khách bấm Đăng nhập / Đăng ký** | Mở hộp thoại: đăng nhập hoặc tạo tài khoản riêng, hoặc **Tiếp tục với Google**. Đăng ký xong được đăng nhập luôn. Đoạn chat khách **đang mở** được chuyển vào tài khoản. Khi tắt tài khoản riêng, nút Đăng nhập chuyển thẳng sang Google như trước. |
| **Đã đăng nhập** | Chat không giới hạn; lịch sử riêng lưu PostgreSQL. Cuối sidebar hiện ảnh + tên; bấm vào để đổi tên hiển thị hoặc đăng xuất. |

Giới hạn khách được **kiểm soát ở server**; giao diện chỉ hiển thị. Câu thứ 4 nhận
HTTP `403` với `detail.code = "guest_limit_reached"`.

## 2. Luồng đăng nhập (Authorization Code + PKCE)

```text
Trình duyệt ──GET /api/auth/google/login──▶ Backend
   Backend: sinh state, nonce, PKCE(S256); lưu trong cookie acne_oauth (ký HMAC, 10 phút)
Trình duyệt ◀──303 accounts.google.com/o/oauth2/v2/auth?...──
Trình duyệt ──đăng nhập Google──▶ Google ──303 /api/auth/google/callback?code&state──▶ Backend
   Backend: so state với cookie → đổi code lấy token (kèm code_verifier)
            → xác minh ID token (chữ ký JWKS, aud, iss, exp) → so nonce
            → upsert app_users theo `sub` → tạo auth_sessions → (chuyển chat khách)
Trình duyệt ◀──303 / + Set-Cookie __Host-acne_session──
```

Căn cứ:
- Google Identity — *OpenID Connect* (server flow: `state` chống giả mạo, `nonce`, xác minh
  ID token, dùng `sub` làm định danh ổn định vì email có thể đổi):
  <https://developers.google.com/identity/openid-connect/openid-connect>
- Google Identity — *Using OAuth 2.0 for Web Server Applications* (redirect URI phải khớp
  tuyệt đối; `http://localhost` được phép khi thử nghiệm):
  <https://developers.google.com/identity/protocols/oauth2/web-server>
- RFC 7636 (PKCE) và RFC 9700 (OAuth 2.0 Security BCP, khuyến nghị PKCE cho cả client có secret).
- ID token được xác minh bằng `google.oauth2.id_token.verify_oauth2_token` (thư viện `google-auth`).

## 3. Các lớp bảo mật

| Lớp | Cách làm |
| --- | --- |
| Cookie phiên | Token ngẫu nhiên 256 bit; cookie `HttpOnly`, `Secure`, `SameSite=Lax`, `Path=/`, tiền tố `__Host-`. DB chỉ lưu **SHA-256** của token. Hết hạn sau `AUTH_SESSION_TTL_HOURS`. Mỗi lần đăng nhập cấp token mới (chống session fixation); đăng xuất xóa bản ghi phía server. |
| Chống CSRF đăng nhập | `state` so khớp với cookie ký HMAC của chính trình duyệt; `nonce` chống phát lại ID token. |
| Chống CSRF API | Mọi `POST/PUT/PATCH/DELETE` phải có header `X-Acne-CSRF: 1` và `Origin` (nếu có) thuộc danh sách cho phép (OWASP *CSRF Prevention Cheat Sheet*: custom request header + verify origin), cộng thêm `SameSite=Lax`. |
| Phân quyền dữ liệu | `chat_sessions.owner_user_id`; mọi truy vấn đọc/sửa/xóa lọc theo chủ sở hữu ngay trong SQL. Phiên của người khác trả `404` (không lộ việc tồn tại). Phát lại `request_id` của người khác trả `409` mà không lộ nội dung. `user_id` client gửi lên bị bỏ qua. |
| Secret | Chỉ ở `.env` (bị `.gitignore`); không log token/code/ID token. Thiếu `AUTH_SECRET_KEY` thì backend dùng khóa tạm theo process (chỉ phù hợp local). |

## 4. Chống lách giới hạn khách

1. **Cookie khách do server cấp**: `GET /auth/me` cấp cookie `HttpOnly` ngẫu nhiên; chat
   bắt buộc có cookie hợp lệ đã đăng ký trong DB (cookie tự bịa bị từ chối `401`).
2. **Đếm nguyên tử**: `UPDATE ... SET question_count = question_count + 1 WHERE question_count < limit`
   — gửi song song cũng không vượt hạn mức. Lượt lỗi/hủy được hoàn lại.
3. **Hạn mức theo IP mỗi ngày** (`GUEST_IP_DAILY_LIMIT`, mặc định 20): xóa cookie để thành
   "khách mới" vẫn bị chặn khi cùng IP đã dùng hết. IP được băm HMAC trước khi lưu. Backend
   chỉ tin `X-Real-IP` từ proxy trong `AUTH_TRUSTED_PROXY_CIDRS` (Nginx trong mạng Docker).
4. **Nginx `limit_req`** cho `/api/auth/` (30 request/phút/IP) chống flood tạo cookie khách
   hoặc dò luồng OAuth.

Giới hạn còn lại (đã chấp nhận): người đổi IP liên tục (VPN/proxy xoay vòng) kết hợp xóa
cookie vẫn có thể hỏi thêm. Deploy rộng cho người lạ nên bổ sung CAPTCHA (ví dụ Cloudflare
Turnstile) ở bước cấp cookie khách; bản deploy thử nghiệm hiện tại chủ động không dùng CAPTCHA
và tắt giới hạn khách ([DEPLOYMENT.md](DEPLOYMENT.md)). Khi chạy local, mọi khách chung một IP
nên hạn mức IP là tổng cho cả máy; qua Cloudflare Tunnel, Nginx lấy IP thật từ
`CF-Connecting-IP` nên hạn mức IP tính riêng cho từng người.

## 5. Chuyển đoạn chat khách vào tài khoản

Chat của khách **không** lưu PostgreSQL. Để chuyển được mà không cho client tự gửi lên câu
trả lời giả mạo, server giữ **bản ghi tạm trong Redis** (khóa = cookie khách đã băm + ID đoạn
chat, TTL `GUEST_TRANSCRIPT_TTL_SECONDS`, mặc định 2 giờ). Khi bấm Đăng nhập, frontend gửi
ID đoạn chat đang mở (`claim_session`); callback chỉ chuyển bản ghi thuộc đúng cookie khách
của trình duyệt đó rồi xóa khỏi Redis. Reload trang tạo đoạn chat mới nên bản cũ không còn
được yêu cầu và tự hết hạn. Redis lỗi thì bỏ qua (chat vẫn chạy, chỉ không chuyển được).

## 6. Hướng dẫn tạo OAuth Client trên Google Cloud Console

1. Mở <https://console.cloud.google.com/> → chọn hoặc tạo project.
2. **APIs & Services → OAuth consent screen** (Google Auth Platform → Branding/Audience):
   - User type: **External**; điền tên ứng dụng "Acne Advisor AI", email hỗ trợ, email nhà phát triển.
   - Scopes: `openid`, `.../auth/userinfo.email`, `.../auth/userinfo.profile` (không cần scope nhạy cảm).
   - Khi còn ở chế độ **Testing**, thêm tài khoản Google của bạn vào **Test users**.
3. **APIs & Services → Credentials → Create credentials → OAuth client ID**:
   - Application type: **Web application**.
   - **Authorized redirect URIs** (khớp tuyệt đối, kể cả cổng và không có `/` cuối):
     - Docker Compose: `http://localhost:8088/api/auth/google/callback`
     - Vite dev (`scripts/start_local_dev.ps1`): `http://localhost:5173/api/auth/google/callback`
     - Domain công khai: `https://acneadvisorai.xyz/api/auth/google/callback` ([DEPLOYMENT.md](DEPLOYMENT.md))
   - Authorized JavaScript origins: không bắt buộc (luồng chạy phía server).
4. Sao chép **Client ID** và **Client secret** vào `.env` (không commit):

   ```dotenv
   GOOGLE_OAUTH_CLIENT_ID=xxxxxxxx.apps.googleusercontent.com
   GOOGLE_OAUTH_CLIENT_SECRET=...
   GOOGLE_OAUTH_REDIRECT_URI=http://localhost:8088/api/auth/google/callback
   AUTH_SECRET_KEY=<chuỗi ngẫu nhiên >= 32 ký tự>
   AUTH_PUBLIC_ORIGINS=http://localhost:8088
   ```

   Tạo `AUTH_SECRET_KEY`: `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
   Khi chạy Vite dev, đổi `GOOGLE_OAUTH_REDIRECT_URI` sang URI cổng `5173`.
5. Mở trang bằng **`http://localhost:...`** (không dùng `127.0.0.1`): cookie và redirect URI
   gắn với đúng host đã đăng ký.
6. Khởi tạo schema rồi khởi động lại backend:

   ```powershell
   .\.venv\Scripts\python.exe scripts\init_chat_schema.py
   docker compose up -d --build backend frontend
   ```

7. (Tùy chọn) Gán các đoạn chat cũ (trước khi có đăng nhập, hiện không ai xem được) cho tài
   khoản của bạn **sau khi đã đăng nhập ít nhất một lần**:

   ```powershell
   .\.venv\Scripts\python.exe scripts\init_chat_schema.py --assign-legacy-to ban@gmail.com
   ```

**Một backend, nhiều domain:** `GOOGLE_OAUTH_REDIRECT_URIS` (phân cách bằng dấu phẩy) bổ sung
URI cho domain công khai. Khi bắt đầu đăng nhập, backend chọn URI có host trùng header `Host`
(không khớp thì dùng `GOOGLE_OAUTH_REDIRECT_URI`), lưu URI vào cookie OAuth đã ký và dùng lại
đúng URI đó khi đổi code lấy token, như RFC 6749 §4.1.3 yêu cầu. Nhờ vậy cùng một `.env` đăng
nhập được ở cả `http://localhost:8088` và `https://acneadvisorai.xyz`.

Bản deploy thử nghiệm hiện tại ([DEPLOYMENT.md](DEPLOYMENT.md)) giữ OAuth ở chế độ **Testing**
và thêm email từng người thử vào *Test users*. Deploy rộng hơn cần đưa ứng dụng OAuth sang
**In production** trên Google.

## 7. Biến môi trường

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `GOOGLE_OAUTH_CLIENT_ID`, `GOOGLE_OAUTH_CLIENT_SECRET`, `GOOGLE_OAUTH_REDIRECT_URI` | trống | Thông tin OAuth client; thiếu thì nút Đăng nhập bị vô hiệu hóa. |
| `GOOGLE_OAUTH_REDIRECT_URIS` | trống | Redirect URI bổ sung (phân cách bằng dấu phẩy), chọn theo `Host` của request. |
| `AUTH_SECRET_KEY` | trống | Khóa HMAC cho cookie OAuth tạm và băm IP (≥ 32 ký tự). |
| `AUTH_PUBLIC_ORIGINS` | trống | Origin frontend được phép khi kiểm tra `Origin` (cộng thêm `CORS_ALLOW_ORIGINS`); khi deploy thêm `https://acneadvisorai.xyz`. |
| `AUTH_COOKIE_SECURE` | `true` | Cookie `Secure` + tiền tố `__Host-`. |
| `AUTH_SESSION_TTL_HOURS` | `168` | Thời hạn phiên đăng nhập. |
| `AUTH_POST_LOGIN_REDIRECT` | `/` | Đường dẫn tương đối sau đăng nhập (chặn open redirect). |
| `AUTH_TRUSTED_PROXY_CIDRS` | `172.16.0.0/12` | Proxy được tin header `X-Real-IP`. |
| `ADMIN_OWNER_EMAIL` | trống | Email Google (đã xác minh) của admin chính. Trống = không ai có quyền quản trị. Không commit email thật. |
| `GUEST_LIMITS_ENABLED` | `true` | `false` tắt cả hai hạn mức khách (máy cá nhân); `/auth/me` khi đó không trả `guest` nên giao diện ẩn số lượt. |
| `GUEST_QUESTION_LIMIT` | `3` | Số câu tối đa của khách. |
| `GUEST_IP_DAILY_LIMIT` | `20` | Tổng câu khách mỗi IP mỗi ngày (0 = tắt). |
| `GUEST_TRANSCRIPT_TTL_SECONDS` | `7200` | Thời gian giữ tạm chat khách trong Redis. |
| `LOCAL_AUTH_ENABLED` | `true` | `false` tắt toàn bộ tài khoản riêng (đăng nhập, đăng ký, khôi phục). |
| `LOCAL_SIGNUP_ENABLED` | `true` | `false` chỉ tắt đăng ký mới (khi bị spam); tài khoản đã có vẫn đăng nhập được. |
| `LOCAL_SIGNUP_IP_DAILY_LIMIT` | `5` | Số tài khoản tạo mới mỗi IP mỗi ngày (0 = tắt). |
| `PWNED_PASSWORDS_CHECK` | `true` | Đối chiếu mật khẩu mới với Have I Been Pwned (Mục 11.2). |

## 8. Endpoint

| Method | Endpoint | Quyền | Chức năng |
| --- | --- | --- | --- |
| `GET` | `/auth/me` | mọi người | Trạng thái người gọi; cấp cookie khách nếu chưa có. |
| `PATCH` | `/auth/me` | đã đăng nhập | Sửa một phần hồ sơ: tên hiển thị (1–60 ký tự), ngày sinh (ISO, 1900–hôm nay), giới tính, loại da, sở thích (≤300), giới thiệu (≤500). Hồ sơ chỉ hiển thị trong cài đặt, không gửi cho agent. |
| `POST` | `/auth/logout` | mọi người | Xóa phiên phía server và cookie. |
| `GET` | `/auth/google/login` | mọi người | Bắt đầu đăng nhập Google (`?claim_session=`). |
| `GET` | `/auth/google/callback` | Google | Hoàn tất đăng nhập. |
| `POST` | `/auth/register` | khách | Tạo tài khoản riêng, đăng nhập luôn; trả `recovery_code` một lần. |
| `POST` | `/auth/login` | khách | Đăng nhập tài khoản riêng. |
| `POST` | `/auth/recover` | khách | Đặt lại mật khẩu bằng mã khôi phục hoặc mã admin cấp; trả mã khôi phục mới, đăng xuất mọi thiết bị. |
| `POST` | `/auth/password` | tài khoản riêng | Đổi mật khẩu (cần mật khẩu hiện tại); đăng xuất các thiết bị khác. |
| `POST` | `/auth/recovery-code` | tài khoản riêng | Tạo mã khôi phục mới (cần mật khẩu hiện tại); mã cũ hết hiệu lực. |
| `POST` | `/chat`, `/chat/stream` | khách (giới hạn) hoặc đã đăng nhập | Chat; khách không lưu DB. |
| `GET/PATCH/DELETE` | `/chat/sessions...` | đã đăng nhập | Chỉ trên đoạn chat của chính mình. Danh sách message trả kèm `my_rating` của người gọi. |
| `POST` | `/chat/feedback` | đã đăng nhập | 👍/👎 (`rating` 1 hoặc −1, ghi chú ≤ 500 ký tự) cho câu trả lời đã lưu của chính mình; câu của người khác trả 404, bấm lại thì ghi đè. Chỉ con số được gửi sang Langfuse (điểm `user_feedback`), ghi chú chỉ nằm trong PostgreSQL. |
| `GET` | `/admin/feedback` | admin chính, admin phụ | 50 câu trả lời bị 👎 gần nhất: câu hỏi, trích câu trả lời, ghi chú, mã request; không kèm danh tính người đánh giá. |
| `GET` | `/admin/users` | admin chính, admin phụ | Danh sách tài khoản kèm vai trò và số đoạn chat. |
| `PUT` | `/admin/users/{id}/role` | admin chính | Bổ nhiệm (`admin`) hoặc gỡ (`user`) admin phụ. Tài khoản riêng không bổ nhiệm được (`403 local_account_not_promotable`). |
| `POST` | `/admin/users/{id}/reset-code` | admin chính, admin phụ | Cấp mã đặt lại mật khẩu cho tài khoản riêng của người khác (một lần, hạn 24 giờ). |
| `DELETE` | `/admin/users/{id}` | admin chính, admin phụ | Xóa tài khoản thường cùng toàn bộ chat và phiên đăng nhập. |
| `GET` | `/admin/knowledge`, `/admin/knowledge/jobs/{id}` | admin chính, admin phụ | Bộ tài liệu, kho đang phục vụ, tiến trình cập nhật. |
| `POST` | `/admin/knowledge/documents` | admin chính, admin phụ | Nạp thêm tài liệu (multipart, ≤ 25 MB). |
| `PATCH`, `DELETE` | `/admin/knowledge/documents/{source_id}` | admin chính | Sửa/thay tệp hoặc gỡ tài liệu **đã nạp**; tài liệu gốc bị khóa. |

## 9. Vai trò quản trị

| Vai trò | Xác định | Quyền |
| --- | --- | --- |
| **Admin chính** | Tài khoản **Google** có email trùng `ADMIN_OWNER_EMAIL` (Google đã xác minh email). Tài khoản riêng khai email này vẫn chỉ là người dùng. | Bổ nhiệm/gỡ admin phụ, xóa tài khoản thường, nạp/sửa/xóa tài liệu đã nạp. Không ai đổi quyền hay xóa được tài khoản này. |
| **Admin phụ** | Tài khoản Google có `app_users.role = 'admin'`, do admin chính bổ nhiệm | Xóa tài khoản thường, nạp thêm tài liệu. |
| **Người dùng** | Mặc định | Chỉ chat bằng model Gemini. |

- Vai trò tính ở server trên mỗi request từ cookie phiên; giao diện chỉ ẩn/hiện nút.
- Model cục bộ (Ollama/Qwen) chỉ dành cho admin chính và admin phụ: `GET /models` chỉ liệt kê nó cho admin, `POST /chat` và `/chat/stream` với `llm_provider=ollama` từ khách hoặc người dùng thường trả `403 model_not_allowed` (kiểm tra trước khi trừ lượt khách). Lý do: một câu trả lời Qwen chiếm GPU khoảng 90–100 s.
- Không ai tự đổi quyền hoặc tự xóa chính mình; admin phụ phải được gỡ quyền trước khi bị xóa.
- Xóa tài khoản xóa tin nhắn, đoạn chat, phiên đăng nhập rồi bản ghi tài khoản trong **một transaction**: cookie cũ mất hiệu lực ngay, lần đăng nhập Google sau tạo tài khoản mới trống.
- Giao diện: menu bánh răng → **Quản trị hệ thống**; tài khoản admin có tag nhỏ "Admin" cạnh tên.
- Cột `role` được thêm bằng `scripts/init_chat_schema.py` (`ADD COLUMN IF NOT EXISTS`, không mất dữ liệu).

## 10. Kiểm thử

`tests/api/test_auth_and_ownership.py` (Google được mock) kiểm: callback hợp lệ/không hợp lệ
(sai state, sai nonce, ID token sai, người dùng từ chối, login CSRF), thuộc tính cookie,
cách ly hai tài khoản trên mọi endpoint, giới hạn 3 câu (kể cả song song), cookie khách
giả, hạn mức IP, hoàn lượt khi lỗi, chuyển chat khách khi đăng nhập, CSRF, phân quyền admin
chính/phụ, xóa tài khoản và quyền trên bộ tài liệu.
`tests/api/test_local_accounts.py` và `tests/test_passwords.py` kiểm tài khoản riêng (Mục 11.6).

## 11. Tài khoản riêng (tên đăng nhập + mật khẩu)

Dành cho người không muốn dùng Google. Không có email xác minh, nên tài khoản riêng **không
bao giờ có quyền quản trị** và việc khôi phục dựa vào mã khôi phục hoặc admin.

### 11.1 Tên đăng nhập và email

- 3–32 ký tự `a-z 0-9 . _ -`, không đứng đầu/cuối hoặc liền nhau; không phân biệt hoa thường
  (so sánh trên dạng chữ thường, cột `username_canonical` UNIQUE), hiển thị đúng như người dùng
  gõ. Chặn tên dễ giả mạo (`admin`, `support`, `acne-advisor`...). Nguồn: RFC 8265 (PRECIS
  UsernameCaseMapped).
- Email không bắt buộc, chỉ để hiển thị; hệ thống không gửi thư, không dùng email để khôi phục
  hay để cấp quyền. Sửa được trong **Thông tin cá nhân**.

### 11.2 Mật khẩu

| Luật | Giá trị | Nguồn |
| --- | --- | --- |
| Độ dài | 15–128 ký tự (đếm code point Unicode sau chuẩn hoá NFC); không ép chữ hoa/số/ký tự đặc biệt; cho dán và trình quản lý mật khẩu | NIST SP 800-63B-4 §3.1.1.2 (tối thiểu 15 khi mật khẩu là yếu tố duy nhất, không áp luật thành phần) |
| Danh sách chặn | Mật khẩu chứa tên đăng nhập/email/tên dịch vụ, chuỗi lặp hoặc dãy liên tiếp, và mật khẩu đã lộ theo Have I Been Pwned | NIST SP 800-63B-4 §3.1.1.2; OWASP Authentication Cheat Sheet |
| Have I Been Pwned | Range API k-anonymity: chỉ gửi 5 ký tự hex đầu của SHA-1, bật `Add-Padding`, timeout 2 s; lỗi mạng thì bỏ qua (không chặn đăng ký) | haveibeenpwned.com/API/v3#PwnedPasswords |
| Lưu trữ | Argon2id (`argon2-cffi`, m = 64 MiB, t = 3, p = 4), tự băm lại khi tham số đổi; tối đa 4 phép băm đồng thời/tiến trình | OWASP Password Storage Cheat Sheet; RFC 9106 |

### 11.3 Đăng nhập và chống dò mật khẩu

- Sai tên hoặc sai mật khẩu đều trả cùng `401 invalid_credentials`; tên không tồn tại vẫn chạy
  một phép kiểm Argon2 giả để thời gian phản hồi như nhau (OWASP Authentication Cheat Sheet).
- Đếm lần sai theo tài khoản (HMAC của tên, bảng `login_throttle`, kể cả tên không tồn tại):
  5 lần đầu miễn phí, sau đó phải chờ 30 s rồi gấp đôi mỗi lần, tối đa 1 giờ (`429
  too_many_attempts` + `Retry-After`). Sai **100 lần liên tiếp** thì mật khẩu bị khoá
  (`password_disabled`) cho tới khi đặt lại bằng mã (NIST SP 800-63B-4 §3.2.2 giới hạn 100 lần).
- Đăng nhập/đăng ký thành công dùng chung cơ chế phiên với Google: token mới mỗi lần (chống
  session fixation), cookie `__Host-`, chuyển đoạn chat khách đang mở.
- Nginx vẫn giới hạn `/api/auth/` 30 request/phút/IP; đăng ký thêm hạn mức
  `LOCAL_SIGNUP_IP_DAILY_LIMIT` tài khoản/IP/ngày (bảng `signup_ip_usage`).

### 11.4 Khôi phục khi quên mật khẩu (không cần email)

| Cách | Luồng |
| --- | --- |
| **Mã khôi phục** | Cấp lúc đăng ký: 20 ký tự Base32 Crockford (~100 bit), hiện **một lần** kèm Sao chép / Tải `.txt`; server chỉ lưu bản băm Argon2. Nhập ở **Quên mật khẩu** cùng mật khẩu mới; bỏ qua gạch nối, khoảng trắng, hoa thường, nhầm O/0 và I/L/1. |
| **Mã do admin cấp** | Người dùng liên hệ admin; admin xác minh qua kênh đã biết rồi bấm **Cấp mã đặt lại** ở Quản trị › Tài khoản. Mã dùng một lần, hết hạn sau 24 giờ; cấp mã mới làm mã cũ mất hiệu lực. Admin phụ chỉ cấp cho tài khoản thường; không ai tự cấp cho mình. |

Đặt lại thành công: mã đã dùng hết hiệu lực, cấp **mã khôi phục mới**, huỷ **mọi** phiên
đăng nhập, không tự đăng nhập. Lần đăng nhập tiếp theo hiện cảnh báo một lần "mật khẩu vừa
được đặt lại bằng ..." để chủ tài khoản phát hiện nếu không phải mình làm. Nhập sai mã cũng bị
đếm và chặn như đăng nhập sai.

Trong **Thông tin cá nhân › Bảo mật**: đổi mật khẩu (cần mật khẩu hiện tại, các thiết bị khác
bị đăng xuất) và tạo mã khôi phục mới.

### 11.5 Trang quản trị

Quản trị › Tài khoản liệt kê tài khoản riêng cùng danh sách với tài khoản Google: tag nguồn
(**Google** / **Tài khoản riêng**), `@tên đăng nhập`, email nếu có, số đoạn chat, lần đăng nhập
cuối, tag **Đã khoá mật khẩu** và **Đã cấp mã đặt lại**. Tìm được theo tên đăng nhập. Xoá tài
khoản riêng giống tài khoản Google thường. API không bao giờ trả bản băm mật khẩu hay mã.

### 11.6 Kiểm thử và triển khai

- `tests/api/test_local_accounts.py`: đăng ký + tự đăng nhập, luật tên/mật khẩu, trùng tên
  không phân biệt hoa thường, hạn mức IP và cờ tắt, lỗi chung, chặn thử sai, khoá sau 100 lần,
  khôi phục bằng mã (một lần, huỷ phiên, mã mới, cảnh báo một lần), đổi mật khẩu, quyền cấp
  mã, tài khoản riêng không thành admin, `/admin/users` không lộ bản băm.
- `tests/test_passwords.py`: k-anonymity HIBP (chỉ gửi tiền tố, bỏ dòng đệm, lỗi mạng), mã
  khôi phục, luật mật khẩu, băm/kiểm.
- Lược đồ: chạy `scripts/init_chat_schema.py` (chỉ `ADD COLUMN IF NOT EXISTS`, cho
  `google_sub` nhận NULL, thêm ràng buộc `ck_app_users_identity`, bảng `login_throttle`,
  `signup_ip_usage`); sao lưu `pg_dump` trước khi chạy trên DB thật.
