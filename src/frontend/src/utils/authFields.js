// Kiểm tra form tài khoản riêng phía trình duyệt, cùng luật với backend (src/auth/passwords.py).
// Chỉ để báo lỗi sớm cho dễ dùng; server luôn kiểm tra lại và là nơi quyết định.

export const USERNAME_MIN_CHARS = 3;
export const USERNAME_MAX_CHARS = 32;
// NIST SP 800-63B-4 §3.1.1.2: mật khẩu một yếu tố tối thiểu 15 ký tự, cho phép ≥ 64.
export const PASSWORD_MIN_CHARS = 15;
export const PASSWORD_MAX_CHARS = 128;
export const EMAIL_MAX_CHARS = 254;

const USERNAME_PATTERN = /^[a-z0-9](?:[a-z0-9]|[._-](?=[a-z0-9]))*$/;
const EMAIL_PATTERN = /^[^@\s]+@[^@\s]+\.[^@\s]+$/;

export const USERNAME_HINT = 'Chữ không dấu, số và . _ - (không đứng đầu, cuối hoặc liền nhau).';

/** Độ dài theo code point Unicode sau chuẩn hoá NFC, giống cách server đếm. */
export function passwordLength(password) {
  return Array.from(String(password || '').normalize('NFC')).length;
}

export function validateUsername(value) {
  const name = String(value || '').trim().toLowerCase();
  if (!name) return 'Nhập tên đăng nhập.';
  if (name.length < USERNAME_MIN_CHARS || name.length > USERNAME_MAX_CHARS) {
    return `Tên đăng nhập gồm ${USERNAME_MIN_CHARS}–${USERNAME_MAX_CHARS} ký tự.`;
  }
  if (!USERNAME_PATTERN.test(name)) return 'Tên đăng nhập chỉ gồm chữ không dấu, số và . _ - (không đứng đầu, cuối hoặc liền nhau).';
  return null;
}

export function validateNewPassword(value) {
  const length = passwordLength(value);
  if (length === 0) return 'Nhập mật khẩu.';
  if (length < PASSWORD_MIN_CHARS) return `Mật khẩu cần ít nhất ${PASSWORD_MIN_CHARS} ký tự.`;
  if (length > PASSWORD_MAX_CHARS) return `Mật khẩu tối đa ${PASSWORD_MAX_CHARS} ký tự.`;
  return null;
}

export function validateOptionalEmail(value) {
  const email = String(value || '').trim();
  if (!email) return null;
  if (email.length > EMAIL_MAX_CHARS || !EMAIL_PATTERN.test(email)) return 'Email không hợp lệ.';
  return null;
}

/** Mã khôi phục 20 ký tự (bỏ gạch nối/khoảng trắng) theo bảng chữ Base32 Crockford. */
export function validateRecoveryCode(value) {
  const compact = String(value || '').replace(/[\s-]/g, '');
  if (!compact) return 'Nhập mã khôi phục.';
  if (compact.length !== 20) return 'Mã khôi phục gồm 20 ký tự (dạng XXXX-XXXX-XXXX-XXXX-XXXX).';
  return null;
}

/** Nội dung tệp .txt người dùng tải về để cất mã khôi phục. */
export function recoveryCodeFileText(username, code, createdAt = new Date()) {
  const stamp = createdAt.toLocaleString('vi-VN', { hour12: false });
  return [
    'Acne Advisor AI - Mã khôi phục tài khoản',
    '',
    `Tên đăng nhập: ${username}`,
    `Mã khôi phục:  ${code}`,
    `Tạo lúc:       ${stamp}`,
    '',
    'Dùng mã này ở mục "Quên mật khẩu" nếu bạn quên mật khẩu.',
    'Mỗi mã chỉ dùng được một lần; sau khi dùng, hệ thống cấp mã mới.',
    'Giữ kín mã này: ai có mã đều đặt lại được mật khẩu của bạn.',
    '',
  ].join('\r\n');
}

const NOTICE_LABELS = {
  recovery_code: 'bằng mã khôi phục',
  admin_reset: 'bằng mã do quản trị viên cấp',
};

/** Thông báo bảo mật dạng `loại|thời điểm ISO` từ server → câu tiếng Việt. */
export function securityNoticeText(notice) {
  if (!notice) return null;
  const [kind, iso] = String(notice).split('|');
  const label = NOTICE_LABELS[kind];
  if (!label) return null;
  const date = new Date(iso);
  const when = Number.isNaN(date.getTime()) ? '' : ` lúc ${date.toLocaleString('vi-VN', { hour12: false })}`;
  return `Mật khẩu tài khoản này vừa được đặt lại ${label}${when}. Nếu không phải bạn, hãy đổi mật khẩu và tạo mã khôi phục mới ngay trong Thông tin cá nhân.`;
}
