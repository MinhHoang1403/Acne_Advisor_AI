import { buildApiUrl } from '../config/api.js';
import { fetchJson } from './chatApi.js';

// Module gọi các endpoint xác thực. Cookie phiên là HttpOnly nên JavaScript không đọc
// được token; trạng thái đăng nhập luôn lấy từ `GET /auth/me`.

/**
 * Trạng thái người gọi: tài khoản đã đăng nhập hoặc khách kèm hạn mức câu hỏi.
 * Lần gọi đầu tiên của khách cũng nhận cookie khách do server cấp.
 */
export async function fetchCurrentUser() {
  return fetchJson(buildApiUrl('/auth/me'), { cache: 'no-store' });
}

/** Cập nhật một phần hồ sơ của chính người đang đăng nhập; chỉ gửi các trường đã đổi. */
export async function updateProfile(changes) {
  return fetchJson(buildApiUrl('/auth/me'), {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(changes),
  });
}

export async function logout() {
  return fetchJson(buildApiUrl('/auth/logout'), { method: 'POST' });
}

/**
 * URL bắt đầu đăng nhập Google. `claimSessionId` là đoạn chat khách đang mở; server
 * chỉ chuyển nội dung do chính nó giữ tạm cho cookie khách của trình duyệt này.
 */
export function googleLoginUrl(claimSessionId = null) {
  const params = new URLSearchParams();
  if (claimSessionId) params.set('claim_session', claimSessionId);
  const query = params.toString();
  return buildApiUrl(`/auth/google/login${query ? `?${query}` : ''}`);
}

const LOGIN_ERROR_MESSAGES = {
  access_denied: 'Bạn đã huỷ đăng nhập Google.',
  invalid_state: 'Phiên đăng nhập đã hết hạn hoặc không hợp lệ. Vui lòng thử lại.',
  invalid_nonce: 'Không xác minh được phản hồi từ Google. Vui lòng thử lại.',
  invalid_id_token: 'Không xác minh được tài khoản Google. Vui lòng thử lại.',
  email_not_verified: 'Email Google của bạn chưa được xác minh.',
  token_exchange_failed: 'Không kết nối được tới Google. Vui lòng thử lại.',
  not_configured: 'Đăng nhập Google chưa được cấu hình trên máy chủ.',
  server_error: 'Máy chủ gặp lỗi khi đăng nhập. Vui lòng thử lại.',
};

export function loginErrorMessage(code) {
  if (!code) return null;
  return LOGIN_ERROR_MESSAGES[code] || 'Đăng nhập không thành công. Vui lòng thử lại.';
}
