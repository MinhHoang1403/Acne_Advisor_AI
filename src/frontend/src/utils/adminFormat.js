// Hàm thuần cho trang quản trị: nhãn vai trò, quyền hiển thị nút, định dạng số liệu.
// Server vẫn kiểm tra lại mọi quyền; các hàm này chỉ để giao diện không đưa ra nút vô dụng.

export const ROLE_LABELS = {
  owner: 'Admin chính',
  admin: 'Admin phụ',
  user: 'Người dùng',
};

export function isAdminRole(role) {
  return role === 'owner' || role === 'admin';
}

export function isLocalAccount(user) {
  return user?.auth_provider === 'local';
}

/**
 * Chỉ admin chính đổi quyền, không tự đổi mình và không ai đổi được admin chính. Tài khoản
 * riêng không được bổ nhiệm admin (đăng ký tự do, không có xác minh danh tính bên ngoài).
 */
export function canChangeRole(viewer, target) {
  if (viewer?.role !== 'owner' || target.id === viewer.id || target.role === 'owner') return false;
  return !(isLocalAccount(target) && target.role !== 'admin');
}

/** Admin cấp mã đặt lại mật khẩu cho tài khoản riêng của người khác. */
export function canIssueResetCode(viewer, target) {
  if (!isAdminRole(viewer?.role) || target.id === viewer.id || !isLocalAccount(target)) return false;
  return viewer.role === 'owner' || target.role === 'user';
}

/** Dòng nhận diện tài khoản: @tên đăng nhập (kèm email nếu có) hoặc email Google. */
export function accountIdentifier(user) {
  if (isLocalAccount(user)) return user.email ? `@${user.username} · ${user.email}` : `@${user.username}`;
  return user.email || 'Không có email';
}

/** Chuỗi tìm kiếm của một tài khoản: tên hiển thị, email và tên đăng nhập. */
export function accountSearchText(user) {
  return `${user.display_name} ${user.email || ''} ${user.username || ''}`.toLowerCase();
}

/** Admin chính và admin phụ chỉ xóa được tài khoản thường, không tự xóa mình. */
export function canDeleteUser(viewer, target) {
  return isAdminRole(viewer?.role) && target.id !== viewer.id && target.role === 'user';
}

export function deleteBlockedReason(viewer, target) {
  if (target.id === viewer?.id) return 'Không thể tự xóa tài khoản của chính mình.';
  if (target.role === 'owner') return 'Không ai được xóa tài khoản admin chính.';
  if (target.role === 'admin') return 'Cần gỡ quyền admin phụ trước khi xóa tài khoản.';
  return null;
}

export function formatBytes(bytes) {
  if (bytes == null || Number.isNaN(Number(bytes))) return '';
  const value = Number(bytes);
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(value < 10 * 1024 ? 1 : 0)} KB`;
  return `${(value / (1024 * 1024)).toFixed(1)} MB`;
}

export function formatDateTime(value) {
  if (!value) return '';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '';
  return date.toLocaleString('vi-VN', {
    day: '2-digit',
    month: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export function formatNumber(value) {
  return value == null ? '' : Number(value).toLocaleString('vi-VN');
}

// Các bước của một lần cập nhật kho, theo đúng thứ tự backend ghi vào `stage`.
export const JOB_STEPS = [
  { stage: 'backup', label: 'Sao lưu kho hiện tại' },
  { stage: 'registering', label: 'Cập nhật danh mục' },
  { stage: 'building', label: 'Phân tích và tạo vector' },
  { stage: 'activating', label: 'Chuyển sang kho mới' },
  { stage: 'verifying', label: 'Kiểm tra kho mới' },
];

/** Vị trí bước hiện tại (0-based); -1 khi job còn chờ. */
export function jobStepIndex(job) {
  return JOB_STEPS.findIndex((step) => step.stage === job?.stage);
}

export function isJobActive(job) {
  return job?.status === 'queued' || job?.status === 'running';
}

export const JOB_KIND_LABELS = {
  add: 'Nạp tài liệu',
  update: 'Sửa tài liệu',
  delete: 'Xóa tài liệu',
};

const DOCUMENT_TYPE_LABELS = {
  '.pdf': 'PDF',
  '.docx': 'DOCX',
  '.txt': 'TXT',
  '.md': 'MD',
  '.markdown': 'MD',
  '.json': 'JSON',
};

export function documentTypeLabel(filename) {
  const match = /\.[^.]+$/.exec(String(filename || '').toLowerCase());
  return (match && DOCUMENT_TYPE_LABELS[match[0]]) || 'TỆP';
}

export function isSupportedDocument(filename, supportedTypes) {
  const match = /\.[^.]+$/.exec(String(filename || '').toLowerCase());
  return Boolean(match && supportedTypes.includes(match[0]));
}

/** Tên tài liệu gợi ý từ tên tệp: bỏ đuôi, đổi gạch nối/gạch dưới thành khoảng trắng. */
export function titleFromFilename(filename) {
  return String(filename || '')
    .replace(/\.[^.]+$/, '')
    .replace(/[_-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}
