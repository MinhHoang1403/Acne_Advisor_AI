import { buildApiUrl } from '../config/api.js';
import { fetchJson } from './chatApi.js';

// Gọi API trang quản trị. Quyền luôn do server quyết định từ cookie phiên; giao diện chỉ
// ẩn/hiện nút cho dễ dùng chứ không phải lớp bảo vệ.

const UPLOAD_TIMEOUT_MS = 120000;

async function adminRequest(path, options, timeoutMs) {
  try {
    return await fetchJson(buildApiUrl(path), { cache: 'no-store', ...options }, timeoutMs);
  } catch (error) {
    if (error?.code === 'admin_unavailable') {
      error.message = 'Dịch vụ quản trị tạm thời chưa sẵn sàng. Vui lòng thử lại sau.';
    } else if (error?.name === 'TimeoutError') {
      error.message = 'Máy chủ phản hồi quá lâu. Vui lòng thử lại.';
    } else if (error instanceof TypeError) {
      // fetch() ném TypeError khi mất kết nối (thông điệp gốc của trình duyệt là tiếng Anh).
      error.message = 'Không kết nối được máy chủ. Vui lòng kiểm tra kết nối rồi thử lại.';
    }
    throw error;
  }
}

export function fetchAdminUsers() {
  return adminRequest('/admin/users');
}

export function setUserRole(userId, role) {
  return adminRequest(`/admin/users/${encodeURIComponent(userId)}/role`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ role }),
  });
}

/** Cấp mã đặt lại mật khẩu (dùng một lần, hạn 24 giờ) cho tài khoản riêng. */
export function issueResetCode(userId) {
  return adminRequest(`/admin/users/${encodeURIComponent(userId)}/reset-code`, { method: 'POST' });
}

export function deleteUser(userId) {
  return adminRequest(`/admin/users/${encodeURIComponent(userId)}`, { method: 'DELETE' });
}

export function fetchNegativeFeedback() {
  return adminRequest('/admin/feedback');
}

export function fetchKnowledge() {
  return adminRequest('/admin/knowledge');
}

export function fetchKnowledgeJob(jobId) {
  return adminRequest(`/admin/knowledge/jobs/${encodeURIComponent(jobId)}`);
}

function documentForm({ file, title, authority, originalUrl }) {
  const form = new FormData();
  if (file) form.append('file', file);
  // Chuỗi rỗng nghĩa là "không đổi": server chỉ áp các trường có nội dung.
  if (title?.trim()) form.append('title', title.trim());
  if (authority?.trim()) form.append('authority', authority.trim());
  if (originalUrl?.trim()) form.append('original_url', originalUrl.trim());
  return form;
}

export function uploadDocument(fields) {
  return adminRequest(
    '/admin/knowledge/documents',
    { method: 'POST', body: documentForm(fields) },
    UPLOAD_TIMEOUT_MS,
  );
}

export function updateDocument(sourceId, fields) {
  return adminRequest(
    `/admin/knowledge/documents/${encodeURIComponent(sourceId)}`,
    { method: 'PATCH', body: documentForm(fields) },
    UPLOAD_TIMEOUT_MS,
  );
}

export function deleteDocument(sourceId) {
  return adminRequest(`/admin/knowledge/documents/${encodeURIComponent(sourceId)}`, {
    method: 'DELETE',
  });
}
