# Deploy công khai qua Cloudflare Tunnel

> **Trạng thái (2026-12-07):** đã triển khai và chạy được tại <https://acneadvisorai.xyz>. Kết quả kiểm chứng ở Mục 11.

Tài liệu ghi lại **kế hoạch đã chốt**, phần hạ tầng đã dựng, phần code đã đổi và quy trình
vận hành khi đưa Acne Advisor AI ra Internet cho một nhóm nhỏ người dùng thử (dưới 10 người).
Đọc tài liệu này trước khi thay đổi bất kỳ thứ gì liên quan tới domain, tunnel hoặc đăng nhập.

## 1. Mô hình triển khai

Máy cá nhân của chủ dự án **là server**. Không thuê VPS, không mở cổng router.

```text
Trình duyệt ──HTTPS──► Cloudflare (acneadvisorai.xyz, TLS, chống DDoS)
                              │  kết nối do máy nhà chủ động mở ra (outbound)
                              ▼
                    container cloudflared (profile "public")
                              │  http://frontend:8080 (mạng Docker nội bộ)
                              ▼
                    container frontend (Nginx) ──/api──► backend ──► Qdrant/Neo4j/PostgreSQL/Redis
                                                            └──► Gemini API, Ollama (máy host)
```

- Web chỉ hoạt động khi **máy bật, Docker Desktop chạy và stack đã `up`**. Tắt máy hoặc
  dừng Docker thì domain trả lỗi 1033/502 của Cloudflare. Ollama chỉ cần cho admin dùng Qwen.
- Mọi cổng của stack vẫn chỉ publish trên `127.0.0.1`; Internet chỉ vào được qua tunnel.
- Chi phí: domain `.xyz` (~1–2 USD năm đầu), Cloudflare Free + Zero Trust Free (0 USD),
  Gemini Free Tier (0 USD).

## 2. Các quyết định đã chốt

| # | Vấn đề | Quyết định | Lý do |
| --- | --- | --- | --- |
| 1 | Model hiển thị cho người dùng | Ẩn Qwen (Ollama) với mọi người trừ admin; hiện lại **Gemini 3.1 Flash-Lite** trong ô chọn model | Một câu trả lời Qwen chiếm GPU 90–100 s, vài người dùng đồng thời sẽ nghẽn máy. Khi quota Gemini 3.5 hết, người dùng tự chuyển sang 3.1. Chuỗi dự phòng phía server (3.5 → 3.1 → Qwen nếu bật) giữ nguyên. |
| 2 | Đăng nhập | Google OAuth giữ chế độ **Testing**; chủ dự án tự thêm email từng người thử vào *Test users* | Không cần Google xét duyệt ứng dụng; tối đa 100 test user. |
| 3 | Giới hạn khách | `GUEST_LIMITS_ENABLED=false` | Nhóm thử nhỏ, được báo trước giờ mở web; muốn hỏi thoải mái. |
| 4 | CAPTCHA (Turnstile) | Không thêm | Web chỉ mở trong khung giờ báo trước cho nhóm thử. |
| 5 | Trang bảo trì | Không thêm | Chủ dự án báo trực tiếp cho người thử khi web hoạt động. |
| 6 | Domain | Mua domain rẻ nhất: **`acneadvisorai.xyz`** | Chỉ dùng để thử, không cần `.com`. |
| 7 | Giới hạn tần suất chat | Nginx `limit_req` cho `POST /api/chat` và `/api/chat/stream`: **6 câu/phút mỗi IP, burst 3**, vượt mức trả `429` | Chặn một IP gửi liên tục làm cạn quota Gemini, kể cả tài khoản đăng nhập vẫn chat thoải mái ở nhịp người gõ (một câu trả lời ~5 s). Xem lịch sử, đổi tên, xóa phiên không bị giới hạn. Điều chỉnh theo log thật nếu người dùng chạm ngưỡng. |

## 3. Hạ tầng đã dựng (thao tác trên web, không nằm trong repo)

| Thành phần | Trạng thái |
| --- | --- |
| Domain | `acneadvisorai.xyz` mua tại **Porkbun** (tháng 12/2026, 1 năm), **đã tắt auto-renew**. Đã xác minh email chủ sở hữu và bật 2FA cho tài khoản Porkbun (2026-12-07). |
| DNS | Zone thêm vào Cloudflare (gói Free); nameserver ở Porkbun đã đổi sang 2 nameserver Cloudflare cấp. |
| Zero Trust | Bật gói Free (cần phương thức thanh toán nhưng 0 USD). |
| Tunnel | Tên `acne-advisor`, kiểu cloudflared. Published application route: `acneadvisorai.xyz` → `http://frontend:8080`. Trạng thái *Inactive* cho tới khi container `cloudflared` chạy. |
| Token tunnel | Chỉ nằm trong `.env` của máy chạy (`CLOUDFLARE_TUNNEL_TOKEN`). Không commit, không dán vào chat. Lộ token = người khác chạy được tunnel thay mình → vào Zero Trust *Refresh token* để thu hồi. |

## 4. Thay đổi trong code

| Phần | File | Nội dung |
| --- | --- | --- |
| Tunnel | `docker-compose.yml` | Service `cloudflared` (image ghim digest), chỉ chạy khi profile `public` bật; đọc `TUNNEL_TOKEN` từ `CLOUDFLARE_TUNNEL_TOKEN`; chạy sau khi frontend healthy; read-only, bỏ mọi capability; healthcheck `cloudflared tunnel ready`. Không publish cổng. |
| IP thật | `src/frontend/nginx.conf` | `set_real_ip_from 172.16.0.0/12` + `real_ip_header CF-Connecting-IP`: giới hạn tần suất đăng nhập và `X-Real-IP` gửi backend là IP từng người thay vì IP chung của container cloudflared. |
| Giới hạn chat | `src/frontend/nginx.conf` | Zone `chat_per_ip` (`rate=6r/m`, `burst=3 nodelay`) và `location ~ ^/api/chat(/stream)?$` riêng, chép đủ cấu hình proxy SSE của `/api/`. Nguồn: tài liệu `ngx_http_limit_req_module`. |
| Ẩn tài liệu API | `src/frontend/nginx.conf` | `/api/docs`, `/api/redoc`, `/api/openapi.json` trả `404` qua web; vẫn xem được ở `http://127.0.0.1:8000/docs` trên máy. |
| Model local chỉ cho admin | `src/auth/identity.py`, `src/api/app.py`, `src/api/chat_routes.py` | `GET /models` chỉ liệt kê Ollama cho admin chính/admin phụ; `POST /chat`, `/chat/stream` với provider `ollama` từ người khác trả `403 model_not_allowed` (kiểm tra trước khi trừ lượt khách). |
| Nhiều redirect URI | `src/auth/config.py`, `src/auth/google_oidc.py`, `src/api/auth_routes.py` | `GOOGLE_OAUTH_REDIRECT_URIS` bổ sung URI cho domain. Lúc bắt đầu đăng nhập, backend chọn URI có host trùng `Host` của request (localhost hoặc domain), lưu trong cookie OAuth đã ký và dùng **đúng URI đó** khi đổi code lấy token (RFC 6749 §4.1.3). |
| Ô chọn model | `src/frontend/src/components/ModelSelector.jsx`, `ChatInput.jsx`, `ChatWindow.jsx`, `App.jsx` | Hiện mọi model server trả về (có Gemini 3.1 Flash-Lite); danh sách tải lại khi đăng nhập/đăng xuất/đổi vai trò. |
| Kiểm thử | `tests/test_deployment_config.py`, `tests/api/test_auth_and_ownership.py`, `tests/api/test_api_health.py`, `src/frontend/src/components/uiPresentation.test.js` | Khóa hợp đồng cấu hình tunnel/Nginx/.env.example, redirect URI theo host, quyền model local. |

Pipeline RAG (retrieval, prompt, agent) **không đổi**: fingerprint pipeline giữ nguyên nên
kết quả đánh giá chính thức vẫn có hiệu lực.

## 5. Cấu hình `.env` trên máy chạy

```dotenv
# Bật container cloudflared cùng stack
COMPOSE_PROFILES=public
CLOUDFLARE_TUNNEL_TOKEN=<token của tunnel acne-advisor>

# Đăng nhập Google: URI localhost giữ làm mặc định, thêm URI domain
GOOGLE_OAUTH_REDIRECT_URI=http://localhost:8088/api/auth/google/callback
GOOGLE_OAUTH_REDIRECT_URIS=https://acneadvisorai.xyz/api/auth/google/callback
AUTH_PUBLIC_ORIGINS=http://localhost:8088,https://acneadvisorai.xyz

# Quyết định số 3
GUEST_LIMITS_ENABLED=false
```

`AUTH_COOKIE_SECURE=true` giữ nguyên: domain chạy HTTPS (Cloudflare cấp chứng chỉ).

## 6. Google Cloud Console

Trong OAuth client đang dùng (APIs & Services → Credentials):

1. **Authorized redirect URIs**: giữ `http://localhost:8088/api/auth/google/callback`, thêm
   `https://acneadvisorai.xyz/api/auth/google/callback`.
2. **Authorized JavaScript origins**: thêm `https://acneadvisorai.xyz` (không bắt buộc với luồng
   phía server, thêm để khớp origin).
3. **Audience → Test users**: thêm email Google của từng người thử. Người không có trong danh
   sách thấy lỗi `403 access_denied` của Google khi đăng nhập (vẫn dùng được chế độ khách).

## 7. Vận hành hằng ngày

Bật web (sau khi bật máy):

1. Mở **Docker Desktop** (đợi biểu tượng báo *running*).
2. (Tùy chọn, chỉ để admin dùng Qwen) mở **Ollama**.
3. Khởi động stack — `COMPOSE_PROFILES=public` trong `.env` khiến lệnh này chạy cả tunnel:

   ```powershell
   docker compose up -d
   docker compose ps
   ```

4. Kiểm tra: `acne_cloudflared` ở trạng thái `healthy`, tunnel trên Zero Trust báo *Healthy*,
   mở <https://acneadvisorai.xyz>, `https://acneadvisorai.xyz/api/ready` trả `200`.

Tắt riêng web công khai (stack vẫn chạy trên máy): `docker compose stop cloudflared`.
Tắt toàn bộ: `docker compose stop`. Không dùng `docker compose down -v`.

Xem log tunnel: `docker compose logs --tail 50 cloudflared`.

## 8. Kiểm thử sau khi bật

| Kiểm tra | Kết quả mong đợi |
| --- | --- |
| Mở domain từ điện thoại dùng 4G (khác mạng nhà) | Giao diện tải, có khóa HTTPS |
| Hỏi một câu ở chế độ khách | Trả lời dạng luồng, không hiện số lượt còn lại |
| Câu trả lời dài | Không bị cắt; luồng SSE giữ kết nối qua Cloudflare |
| Đăng nhập Google bằng tài khoản có trong *Test users* | Quay về trang chính, đã đăng nhập |
| Ô chọn model khi là người dùng thường | Chỉ Gemini 3.5 Flash-Lite và Gemini 3.1 Flash-Lite |
| Ô chọn model khi là admin | Có thêm Qwen 3:8B |
| `https://acneadvisorai.xyz/api/docs` | `404` |
| `docker compose logs frontend` | IP của điện thoại, không phải `172.x.x.x` |

## 9. Rủi ro và giới hạn đã biết

- **Thời gian chờ 125 s của Cloudflare:** request không trả byte nào trong 125 s (Proxy Read Timeout
  mặc định, theo tài liệu Cloudflare về lỗi 524) nhận lỗi `524`.
  Giao diện dùng `/chat/stream` gửi tiến trình ngay từ đầu nên không bị ảnh hưởng; gọi thẳng
  `POST /api/chat` (không luồng) với câu hỏi chậm có thể gặp `524`.
- **Quota Gemini Free Tier** dùng chung cho mọi người thử (mỗi câu hỏi tốn khoảng 3 request).
  Hết quota 3.5 thì chuyển sang 3.1 trong ô chọn model.
- **Không giới hạn khách:** ai có link cũng hỏi được và tiêu quota. Chỉ bật tunnel trong khung
  giờ thử; muốn khóa lại thì đặt `GUEST_LIMITS_ENABLED=true` rồi `docker compose up -d backend`.
- **Máy nhà là server:** mất điện, mất mạng, Windows Update khởi động lại máy đều làm web sập.
- **Dữ liệu gửi Google:** câu hỏi đi qua Gemini API Free Tier (Google có thể dùng để cải thiện
  dịch vụ). Đã chấp nhận cho mục đích thử nghiệm; báo người thử không nhập thông tin cá nhân nhạy cảm.

## 10. Việc người dùng tự làm (không tự động hóa được)

- ~~Dán token tunnel vào `.env` (`CLOUDFLARE_TUNNEL_TOKEN`).~~ Đã xong 2026-12-07.
- ~~Cập nhật OAuth client và *Test users* trên Google Cloud Console (Mục 6).~~ Đã xong 2026-12-07.
- Bật Ollama trong *Task Manager → Startup apps* nếu muốn Qwen sẵn sàng sau khi khởi động máy.
- ~~Xác minh email chủ domain trên Porkbun trong 15 ngày; bật 2FA cho tài khoản Porkbun.~~ Đã xong 2026-12-07.
- Trước ngày hết hạn domain (tháng 12/2027): gia hạn thủ công nếu còn dùng.

## 11. Kết quả triển khai (2026-12-07)

Code: PR #195 (merge vào `main`). Tunnel bật bằng `docker compose up -d` với `COMPOSE_PROFILES=public`.

| Hạng mục | Kết quả đo/quan sát |
| --- | --- |
| Container `acne_cloudflared` | `healthy`; 4 kết nối QUIC tới Cloudflare (trạm Hồng Kông); nhận cấu hình route `acneadvisorai.xyz → http://frontend:8080` |
| DNS | `acneadvisorai.xyz` phân giải về IP Cloudflare; HTTPS do Cloudflare cấp |
| Trang chủ, `/api/ready` | `200` |
| `/api/docs` qua domain | `404` (vẫn mở ở `127.0.0.1:8000/docs` trên máy) |
| Khách xem danh sách model | Chỉ Gemini 3.5 Flash-Lite và Gemini 3.1 Flash-Lite |
| Khách gọi model Ollama | `403 model_not_allowed` |
| Chat khách qua `/api/chat/stream` | Sự kiện đầu tiên sau 0,7 s, hoàn tất sau 11,1 s (6 sự kiện tiến trình, 5 đoạn trả lời, 1 sự kiện hoàn tất); không bị lỗi 524 |
| IP trong log Nginx | IP công khai thật của client, không phải `172.x` của container cloudflared |
| Đăng nhập Google trên domain | Google chấp nhận redirect URI của domain (không `redirect_uri_mismatch`); hai lượt callback về `303`; đăng nhập được cả admin chính và admin phụ |
| Danh sách model của admin | Có thêm Qwen 3:8B |
| Fingerprint pipeline | `a5671c8fe523a4c55781d5a0`, không đổi so với bản đánh giá chính thức |
| Kiểm tra thực tế của chủ dự án | Xác nhận web chạy được qua domain |

Sự cố gặp khi bật: ngay sau `docker compose up -d`, `/api/*` trả `502` khoảng 20 s vì `.env` thay
đổi khiến backend được tạo lại và đang khởi động; tự hết khi backend `healthy`.

Chưa kiểm tra: đăng nhập bằng một test user **không phải admin** (đã có test tự động và kiểm tra
API xác nhận người dùng thường chỉ thấy 2 model Gemini).
