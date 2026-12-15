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

function postJson(path, body) {
  return fetchJson(buildApiUrl(path), {
    method: 'POST',
    cache: 'no-store',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

/** Tạo tài khoản riêng; server đăng nhập luôn và trả `recovery_code` (chỉ một lần). */
export function registerAccount({ username, password, email, claimSession }) {
  return postJson('/auth/register', {
    username,
    password,
    email: email || null,
    claim_session: claimSession || null,
  });
}

export function loginWithPassword({ username, password, claimSession }) {
  return postJson('/auth/login', { username, password, claim_session: claimSession || null });
}

/** Đặt lại mật khẩu bằng mã khôi phục hoặc mã admin cấp; trả mã khôi phục mới. */
export function recoverAccount({ username, code, newPassword }) {
  return postJson('/auth/recover', { username, code, new_password: newPassword });
}

export function changePassword({ currentPassword, newPassword }) {
  return postJson('/auth/password', { current_password: currentPassword, new_password: newPassword });
}

export function regenerateRecoveryCode(currentPassword) {
  return postJson('/auth/recovery-code', { current_password: currentPassword });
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

// Mã lỗi 429 của luồng xác thực có thông điệp riêng từ server (số giây phải chờ, hạn mức
// đăng ký); các lỗi 429 khác vẫn dùng thông điệp chung.
const AUTH_RATE_LIMIT_CODES = new Set(['too_many_attempts', 'signup_limited']);

/** Thông điệp hiển thị cho lỗi từ các endpoint tài khoản riêng. */
export function authErrorMessage(error) {
  if (!error) return null;
  if (error.status === 429 && AUTH_RATE_LIMIT_CODES.has(error.code) && error.detailMessage) {
    return error.detailMessage;
  }
  if (error.name === 'TimeoutError') return 'Máy chủ phản hồi quá lâu. Vui lòng thử lại.';
  if (error instanceof TypeError) return 'Không kết nối được máy chủ. Vui lòng kiểm tra kết nối rồi thử lại.';
  return error.message || 'Có lỗi xảy ra. Vui lòng thử lại.';
}

/** Ô nào của form phải hiện lỗi này (để đặt `aria-invalid` và đưa focus về đúng ô). */
export function authErrorField(error) {
  switch (error?.code) {
    case 'invalid_username':
    case 'username_taken':
      return 'username';
    case 'weak_password':
      return 'password';
    case 'invalid_email':
      return 'email';
    default:
      return null;
  }
}
