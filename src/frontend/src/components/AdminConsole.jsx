import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import ConfirmDialog from './ConfirmDialog.jsx';
import FeedbackPanel from './FeedbackPanel.jsx';
import KnowledgeLibrary from './KnowledgeLibrary.jsx';
import RecoveryCodePanel from './RecoveryCodePanel.jsx';
import { deleteUser, fetchAdminUsers, issueResetCode, setUserRole } from '../api/adminApi.js';
import {
  ROLE_LABELS,
  accountIdentifier,
  accountSearchText,
  canChangeRole,
  canDeleteUser,
  canIssueResetCode,
  isLocalAccount,
  deleteBlockedReason,
  formatDateTime,
  formatNumber,
} from '../utils/adminFormat.js';

// Trang quản trị mở từ menu bánh răng: tài khoản, bộ tài liệu của kho tri thức và phản hồi 👎.
// Server quyết định mọi quyền; giao diện chỉ ẩn các nút người xem không dùng được.

const TABS = [
  { id: 'users', label: 'Tài khoản' },
  { id: 'library', label: 'Bộ tài liệu' },
  { id: 'feedback', label: 'Phản hồi' },
];

function initialsOf(name) {
  const words = String(name || '').trim().split(/\s+/).filter(Boolean);
  if (words.length === 0) return '?';
  const letters = words.length === 1 ? words[0].slice(0, 2) : words[0][0] + words[words.length - 1][0];
  return letters.toUpperCase();
}

export function RoleBadge({ role, compact = false }) {
  if (role !== 'owner' && role !== 'admin') return null;
  return (
    <span className={`admin-role-badge admin-role-${role}`}>
      {compact ? 'Admin' : ROLE_LABELS[role]}
    </span>
  );
}

function UserAvatar({ user }) {
  const [failed, setFailed] = useState(false);
  if (user.avatar_url && !failed) {
    return (
      <img
        className="admin-user-avatar"
        src={user.avatar_url}
        alt=""
        referrerPolicy="no-referrer"
        onError={() => setFailed(true)}
      />
    );
  }
  return (
    <span className="admin-user-avatar admin-user-initials" aria-hidden="true">
      {initialsOf(user.display_name)}
    </span>
  );
}

function UsersPanel({ viewer, requestConfirm, notify, showResetCode }) {
  const [users, setUsers] = useState(null);
  const [error, setError] = useState(null);
  const [query, setQuery] = useState('');
  const [busyId, setBusyId] = useState(null);

  const load = useCallback(async () => {
    try {
      setUsers(await fetchAdminUsers());
      setError(null);
    } catch (err) {
      setError(err.message || 'Không tải được danh sách tài khoản.');
    }
  }, []);

  useEffect(() => {
    const timer = setTimeout(load, 0);
    return () => clearTimeout(timer);
  }, [load]);

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    if (!users || !needle) return users || [];
    return users.filter((user) => accountSearchText(user).includes(needle));
  }, [users, query]);

  const changeRole = async (target, role) => {
    setBusyId(target.id);
    try {
      const updated = await setUserRole(target.id, role);
      setUsers((prev) => prev.map((user) => (user.id === updated.id ? { ...user, ...updated } : user)));
      notify(
        'ok',
        role === 'admin'
          ? `${target.display_name} đã trở thành admin phụ.`
          : `Đã gỡ quyền admin phụ của ${target.display_name}.`,
      );
    } catch (err) {
      notify('error', err.message || 'Không đổi được quyền.');
    } finally {
      setBusyId(null);
    }
  };

  const confirmDelete = (target) =>
    requestConfirm({
      title: 'Xóa tài khoản này?',
      message: `Tài khoản ${isLocalAccount(target) ? `@${target.username}` : target.email || target.display_name} và toàn bộ ${formatNumber(
        target.chat_count,
      )} đoạn chat sẽ bị xóa vĩnh viễn. Người dùng sẽ bị đăng xuất và phải đăng nhập lại như tài khoản mới.`,
      confirmLabel: 'Xóa tài khoản',
      onConfirm: async () => {
        setBusyId(target.id);
        try {
          await deleteUser(target.id);
          setUsers((prev) => prev.filter((user) => user.id !== target.id));
          notify('ok', `Đã xóa tài khoản ${target.display_name}.`);
        } catch (err) {
          notify('error', err.message || 'Không xóa được tài khoản.');
        } finally {
          setBusyId(null);
        }
      },
    });

  const confirmResetCode = (target) =>
    requestConfirm({
      title: `Cấp mã đặt lại cho @${target.username}?`,
      message:
        'Chỉ làm khi đã xác minh người yêu cầu đúng là chủ tài khoản (ví dụ hỏi lại qua kênh liên lạc đã biết). ' +
        'Mã dùng được một lần trong 24 giờ; mã cấp trước đó (nếu có) sẽ mất hiệu lực. Mật khẩu hiện tại vẫn dùng được cho tới khi mã được dùng.',
      confirmLabel: 'Cấp mã',
      tone: 'neutral',
      onConfirm: async () => {
        setBusyId(target.id);
        try {
          const result = await issueResetCode(target.id);
          setUsers((prev) =>
            prev.map((user) => (user.id === target.id ? { ...user, reset_code_expires_at: result.expires_at } : user)),
          );
          showResetCode({ username: target.username, code: result.code, expiresAt: result.expires_at });
        } catch (err) {
          notify('error', err.message || 'Không cấp được mã đặt lại.');
        } finally {
          setBusyId(null);
        }
      },
    });

  if (error && !users) {
    return (
      <div className="admin-empty" role="alert">
        <p>{error}</p>
        <button type="button" className="admin-btn" onClick={load}>Thử lại</button>
      </div>
    );
  }
  if (!users) return <div className="admin-loading" aria-live="polite">Đang tải danh sách tài khoản…</div>;

  const adminCount = users.filter((user) => user.role === 'admin').length;
  const localCount = users.filter(isLocalAccount).length;

  return (
    <div className="admin-panel">
      <div className="admin-toolbar">
        <p className="admin-summary">
          <strong>{formatNumber(users.length)}</strong> tài khoản
          <span className="admin-dot" aria-hidden="true">·</span>
          <strong>{formatNumber(adminCount)}</strong> admin phụ
          <span className="admin-dot" aria-hidden="true">·</span>
          <strong>{formatNumber(localCount)}</strong> tài khoản riêng
        </p>
        <div className="admin-search">
          <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
            <path strokeLinecap="round" strokeLinejoin="round" d="M21 21l-4.35-4.35M11 18a7 7 0 100-14 7 7 0 000 14z" />
          </svg>
          <input
            type="search"
            className="admin-search-input"
            placeholder="Tìm theo tên, email hoặc tên đăng nhập"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            aria-label="Tìm tài khoản"
          />
        </div>
      </div>
      {viewer.role === 'admin' && (
        <p className="admin-note">Admin phụ có thể xóa tài khoản thường. Bổ nhiệm hoặc gỡ admin do admin chính thực hiện.</p>
      )}

      <ul className="admin-list" aria-label="Danh sách tài khoản">
        {filtered.map((user) => {
          const self = user.id === viewer.id;
          const busy = busyId === user.id;
          const deletable = canDeleteUser(viewer, user);
          const blocked = !self && !deletable ? deleteBlockedReason(viewer, user) : null;
          return (
            <li key={user.id} className="admin-row">
              <UserAvatar user={user} />
              <div className="admin-row-main">
                <div className="admin-row-title">
                  <span className="admin-row-name" title={user.display_name}>{user.display_name}</span>
                  <RoleBadge role={user.role} />
                  <span className={`admin-source-tag ${isLocalAccount(user) ? 'admin-source-local' : ''}`}>
                    {isLocalAccount(user) ? 'Tài khoản riêng' : 'Google'}
                  </span>
                  {user.password_disabled && (
                    <span className="admin-status-tag admin-status-warn" title="Sai mật khẩu quá nhiều lần liên tiếp; cần đặt lại bằng mã">
                      Đã khoá mật khẩu
                    </span>
                  )}
                  {user.reset_code_expires_at && (
                    <span className="admin-status-tag" title={`Hết hạn ${formatDateTime(user.reset_code_expires_at)}`}>
                      Đã cấp mã đặt lại
                    </span>
                  )}
                  {self && <span className="admin-self-tag">Bạn</span>}
                </div>
                <p className="admin-row-meta">
                  <span title={accountIdentifier(user)}>{accountIdentifier(user)}</span>
                  <span className="admin-dot" aria-hidden="true">·</span>
                  <span>{formatNumber(user.chat_count)} đoạn chat</span>
                  {user.last_login_at && (
                    <>
                      <span className="admin-dot" aria-hidden="true">·</span>
                      <span>Đăng nhập {formatDateTime(user.last_login_at)}</span>
                    </>
                  )}
                </p>
              </div>
              <div className="admin-row-actions">
                {canChangeRole(viewer, user) && (
                  <button
                    type="button"
                    className="admin-btn"
                    disabled={busy}
                    onClick={() => changeRole(user, user.role === 'admin' ? 'user' : 'admin')}
                  >
                    {user.role === 'admin' ? 'Gỡ quyền admin' : 'Bổ nhiệm admin'}
                  </button>
                )}
                {canIssueResetCode(viewer, user) && (
                  <button type="button" className="admin-btn" disabled={busy} onClick={() => confirmResetCode(user)}>
                    Cấp mã đặt lại
                  </button>
                )}
                {deletable && (
                  <button
                    type="button"
                    className="admin-icon-btn admin-icon-danger"
                    disabled={busy}
                    onClick={() => confirmDelete(user)}
                    aria-label={`Xóa tài khoản ${user.display_name}`}
                    title="Xóa tài khoản"
                  >
                    <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
                      <path strokeLinecap="round" strokeLinejoin="round" d="M19 7l-.87 12.14A2 2 0 0116.13 21H7.87a2 2 0 01-1.99-1.86L5 7m5 4v6m4-6v6M4 7h16M9 7V4a1 1 0 011-1h4a1 1 0 011 1v3" />
                    </svg>
                  </button>
                )}
                {blocked && user.role !== 'user' && (
                  <span className="admin-lock" title={blocked} aria-label={blocked}>
                    <svg width="15" height="15" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
                      <path strokeLinecap="round" strokeLinejoin="round" d="M7 11V7a5 5 0 0110 0v4M5 11h14v10H5z" />
                    </svg>
                  </span>
                )}
              </div>
            </li>
          );
        })}
        {filtered.length === 0 && <li className="admin-empty-row">Không có tài khoản phù hợp.</li>}
      </ul>
    </div>
  );
}

export default function AdminConsole({ viewer, onClose }) {
  const [tab, setTab] = useState('users');
  const [confirmRequest, setConfirmRequest] = useState(null);
  const [toast, setToast] = useState(null);
  // Mã đặt lại vừa cấp: chỉ hiện một lần, server chỉ giữ bản băm.
  const [resetCode, setResetCode] = useState(null);
  const dialogRef = useRef(null);
  const tabRefs = useRef({});

  useEffect(() => {
    dialogRef.current?.focus();
  }, []);

  useEffect(() => {
    const handleKey = (event) => {
      // Escape lúc đang mở hộp xác nhận chỉ đóng hộp xác nhận.
      // Escape lúc đang hiện mã đặt lại cũng không đóng (tránh mất mã chưa chép).
      if (event.key === 'Escape' && !confirmRequest && !resetCode) onClose();
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [onClose, confirmRequest, resetCode]);

  useEffect(() => {
    if (!toast) return undefined;
    const timer = setTimeout(() => setToast(null), toast.type === 'error' ? 7000 : 4000);
    return () => clearTimeout(timer);
  }, [toast]);

  const notify = useCallback((type, text) => setToast({ type, text, key: Date.now() }), []);
  const requestConfirm = useCallback((request) => setConfirmRequest(request), []);

  const handleTabKey = (event) => {
    if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft') return;
    const index = TABS.findIndex((item) => item.id === tab);
    const next = TABS[(index + (event.key === 'ArrowRight' ? 1 : TABS.length - 1)) % TABS.length];
    setTab(next.id);
    tabRefs.current[next.id]?.focus();
  };

  return (
    <div className="profile-backdrop" onMouseDown={(event) => event.target === event.currentTarget && onClose()}>
      <div
        ref={dialogRef}
        tabIndex={-1}
        className="admin-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="admin-title"
      >
        <header className="admin-header">
          <div className="admin-heading">
            <h2 id="admin-title" className="admin-title">Quản trị hệ thống</h2>
            <p className="admin-subtitle">
              Bạn đang là <RoleBadge role={viewer.role} />
            </p>
          </div>
          <button type="button" className="profile-close" onClick={onClose} aria-label="Đóng">
            <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M6 6l12 12M18 6L6 18" />
            </svg>
          </button>
        </header>

        <div className="admin-tabs" role="tablist" aria-label="Mục quản trị" onKeyDown={handleTabKey}>
          {TABS.map((item) => (
            <button
              key={item.id}
              ref={(node) => {
                tabRefs.current[item.id] = node;
              }}
              type="button"
              role="tab"
              id={`admin-tab-${item.id}`}
              aria-selected={tab === item.id}
              aria-controls={`admin-tabpanel-${item.id}`}
              tabIndex={tab === item.id ? 0 : -1}
              className={`admin-tab ${tab === item.id ? 'admin-tab-active' : ''}`}
              onClick={() => setTab(item.id)}
            >
              {item.label}
            </button>
          ))}
        </div>

        <div
          className="admin-body"
          role="tabpanel"
          id={`admin-tabpanel-${tab}`}
          aria-labelledby={`admin-tab-${tab}`}
        >
          {tab === 'users' && (
            <UsersPanel viewer={viewer} requestConfirm={requestConfirm} notify={notify} showResetCode={setResetCode} />
          )}
          {tab === 'library' && <KnowledgeLibrary requestConfirm={requestConfirm} notify={notify} />}
          {tab === 'feedback' && <FeedbackPanel />}
        </div>

        {toast && (
          <div key={toast.key} className={`admin-toast admin-toast-${toast.type}`} role="status" aria-live="polite">
            {toast.text}
          </div>
        )}
      </div>

      {confirmRequest && (
        <ConfirmDialog
          title={confirmRequest.title}
          message={confirmRequest.message}
          confirmLabel={confirmRequest.confirmLabel}
          tone={confirmRequest.tone}
          onCancel={() => setConfirmRequest(null)}
          onConfirm={() => {
            const action = confirmRequest.onConfirm;
            setConfirmRequest(null);
            action();
          }}
        />
      )}

      {resetCode && (
        <div className="profile-backdrop">
          <div className="profile-dialog auth-dialog" role="dialog" aria-modal="true" aria-labelledby="admin-reset-title">
            <RecoveryCodePanel
              titleId="admin-reset-title"
              title={`Mã đặt lại cho @${resetCode.username}`}
              description="Gửi mã này cho người dùng qua kênh riêng. Họ nhập mã ở mục Quên mật khẩu để đặt mật khẩu mới."
              username={resetCode.username}
              code={resetCode.code}
              note={`Dùng một lần, hết hạn ${formatDateTime(resetCode.expiresAt)}. Mã chỉ hiện một lần; cấp mã mới sẽ làm mã này mất hiệu lực.`}
              requireAck={false}
              doneLabel="Đóng"
              onDone={() => setResetCode(null)}
            />
          </div>
        </div>
      )}
    </div>
  );
}
