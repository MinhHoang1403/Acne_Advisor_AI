/**
 * Tiện ích localStorage cho bộ nhớ đệm đoạn chat của người dùng ĐÃ ĐĂNG NHẬP.
 *
 * - Khách không lưu gì xuống trình duyệt: reload là mất (yêu cầu sản phẩm).
 * - Mỗi tài khoản có khóa riêng `<key>:<userId>` để hai tài khoản dùng chung một máy
 *   không thấy cache của nhau; đăng xuất sẽ xóa cache của tài khoản đó.
 * - PostgreSQL vẫn là nguồn sự thật; cache chỉ giúp hiển thị nhanh khi backend gián đoạn.
 */

const SESSIONS_KEY = 'acneAdvisorSessions';
const ACTIVE_SESSION_KEY = 'acneAdvisorActiveSession';
const HISTORY_HIDDEN_KEY = 'acneAdvisorHistoryHidden';
const PENDING_CLAIM_KEY = 'acneAdvisorPendingGuestClaim';
const LEGACY_KEYS = [SESSIONS_KEY, ACTIVE_SESSION_KEY, HISTORY_HIDDEN_KEY];

function scopedKey(key, scope) {
  return scope ? `${key}:${scope}` : null;
}

function readItem(key) {
  try {
    return key ? localStorage.getItem(key) : null;
  } catch {
    return null;
  }
}

function writeItem(key, value) {
  if (!key) return;
  try {
    if (value === null || value === undefined) localStorage.removeItem(key);
    else localStorage.setItem(key, value);
  } catch (err) {
    console.warn('Failed to write localStorage:', err);
  }
}

/**
 * Xóa cache cũ không gắn tài khoản (trước khi có đăng nhập) để không lộ trên máy dùng chung.
 */
export function clearLegacyUnscopedCache() {
  for (const key of LEGACY_KEYS) writeItem(key, null);
}

/**
 * Load sessions của một tài khoản và điền các field tùy chọn còn thiếu.
 * @param {string|null} scope - ID tài khoản; null (khách) luôn trả mảng rỗng.
 */
export function loadSessions(scope) {
  try {
    const saved = readItem(scopedKey(SESSIONS_KEY, scope));
    if (!saved) return [];
    return JSON.parse(saved).map((s) => ({
      ...s,
      hidden: s.hidden || false,
      updatedAt: s.updatedAt || s.createdAt || Date.now(),
    }));
  } catch {
    return [];
  }
}

export function saveSessions(scope, sessions) {
  writeItem(scopedKey(SESSIONS_KEY, scope), JSON.stringify(sessions));
}

export function loadActiveSessionId(scope) {
  return readItem(scopedKey(ACTIVE_SESSION_KEY, scope)) || null;
}

export function saveActiveSessionId(scope, id) {
  writeItem(scopedKey(ACTIVE_SESSION_KEY, scope), id || null);
}

export function loadHistoryHiddenAt(scope) {
  const rawValue = readItem(scopedKey(HISTORY_HIDDEN_KEY, scope));
  if (!rawValue) return null;
  const parsed = Number(rawValue);
  return Number.isFinite(parsed) ? parsed : null;
}

export function saveHistoryHiddenAt(scope, hiddenAt) {
  writeItem(scopedKey(HISTORY_HIDDEN_KEY, scope), hiddenAt ? String(hiddenAt) : null);
}

/**
 * Clear local chat cache của một tài khoản.
 */
export function clearLocalChatCache(scope) {
  for (const key of LEGACY_KEYS) writeItem(scopedKey(key, scope), null);
}

/**
 * Ghi nhớ đoạn chat khách đang mở qua lần chuyển trang sang Google (sessionStorage
 * chỉ sống trong tab hiện tại và chỉ chứa ID, không chứa nội dung chat).
 */
export function savePendingGuestClaim(sessionId) {
  try {
    if (sessionId) sessionStorage.setItem(PENDING_CLAIM_KEY, sessionId);
    else sessionStorage.removeItem(PENDING_CLAIM_KEY);
  } catch {
    // sessionStorage có thể bị chặn; khi đó chỉ mất tính năng chuyển chat khách.
  }
}

export function takePendingGuestClaim() {
  try {
    const value = sessionStorage.getItem(PENDING_CLAIM_KEY);
    sessionStorage.removeItem(PENDING_CLAIM_KEY);
    return value || null;
  } catch {
    return null;
  }
}

/**
 * ID đoạn chat ngẫu nhiên khó đoán (UUID v4 từ Web Crypto).
 * @returns {string}
 */
export function generateId() {
  return globalThis.crypto.randomUUID();
}
