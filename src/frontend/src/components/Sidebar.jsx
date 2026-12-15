import { useEffect, useRef, useState } from 'react';
import { resolveConnectionState } from '../utils/connectionState.js';

// Chiều cao menu 3 chấm (3 mục + vạch ngăn) kèm khoảng hở, dùng để quyết định mở lên hay xuống.
const SESSION_MENU_HEIGHT = 150;

function initialsOf(name) {
  const words = String(name || '').trim().split(/\s+/).filter(Boolean);
  if (words.length === 0) return '?';
  const letters = words.length === 1 ? words[0].slice(0, 2) : words[0][0] + words[words.length - 1][0];
  return letters.toUpperCase();
}

// Khu vực tài khoản cuối sidebar: khách thấy nút "Đăng nhập" (số lượt còn lại nằm dưới ô nhập);
// người đã đăng nhập thấy ảnh đại diện, tên, email và nút bánh răng mở menu cài đặt.
function AccountMenu({ onOpenProfile, onOpenAdmin, onLogout }) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef(null);
  const toggleRef = useRef(null);

  useEffect(() => {
    if (!open) return undefined;
    const handlePointer = (event) => {
      if (!rootRef.current?.contains(event.target)) setOpen(false);
    };
    const handleKey = (event) => {
      if (event.key === 'Escape') {
        setOpen(false);
        toggleRef.current?.focus();
      }
    };
    document.addEventListener('mousedown', handlePointer);
    document.addEventListener('keydown', handleKey);
    return () => {
      document.removeEventListener('mousedown', handlePointer);
      document.removeEventListener('keydown', handleKey);
    };
  }, [open]);

  const choose = (action) => () => {
    setOpen(false);
    action?.();
  };

  return (
    <div className="sidebar-account-menu-root" ref={rootRef}>
      <button
        ref={toggleRef}
        type="button"
        className={`sidebar-account-settings ${open ? 'sidebar-account-settings-open' : ''}`}
        onClick={() => setOpen((value) => !value)}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label="Cài đặt tài khoản"
        title="Cài đặt"
      >
        <svg width="18" height="18" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
          <path
            strokeLinecap="round"
            strokeLinejoin="round"
            d="M10.33 4.32c.43-1.76 2.93-1.76 3.35 0a1.72 1.72 0 002.57 1.07c1.55-.94 3.31.83 2.37 2.37a1.72 1.72 0 001.07 2.57c1.76.43 1.76 2.93 0 3.35a1.72 1.72 0 00-1.07 2.57c.94 1.55-.83 3.31-2.37 2.37a1.72 1.72 0 00-2.57 1.07c-.43 1.76-2.93 1.76-3.35 0a1.72 1.72 0 00-2.57-1.07c-1.55.94-3.31-.83-2.37-2.37a1.72 1.72 0 00-1.07-2.57c-1.76-.43-1.76-2.93 0-3.35a1.72 1.72 0 001.07-2.57c-.94-1.55.83-3.31 2.37-2.37.99.6 2.29.07 2.57-1.07z"
          />
          <circle cx="12" cy="12" r="3" />
        </svg>
      </button>
      {open && (
        <div className="sidebar-account-menu" role="menu" aria-label="Cài đặt tài khoản">
          <button type="button" role="menuitem" className="sidebar-account-menu-item" onClick={choose(onOpenProfile)}>
            <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z" />
            </svg>
            Thông tin cá nhân
          </button>
          {onOpenAdmin && (
            <button type="button" role="menuitem" className="sidebar-account-menu-item" onClick={choose(onOpenAdmin)}>
              <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
                <path strokeLinecap="round" strokeLinejoin="round" d="M12 3l7 3v5c0 4.5-3 8.3-7 10-4-1.7-7-5.5-7-10V6l7-3z" />
                <path strokeLinecap="round" strokeLinejoin="round" d="M9 12l2 2 4-4" />
              </svg>
              Quản trị hệ thống
            </button>
          )}
          <div className="sidebar-account-menu-divider" role="separator" />
          <button
            type="button"
            role="menuitem"
            className="sidebar-account-menu-item sidebar-account-menu-danger"
            onClick={choose(onLogout)}
          >
            <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" d="M17 16l4-4m0 0l-4-4m4 4H7m6 4v1a3 3 0 01-3 3H6a3 3 0 01-3-3V7a3 3 0 013-3h4a3 3 0 013 3v1" />
            </svg>
            Đăng xuất
          </button>
        </div>
      )}
    </div>
  );
}

function AccountPanel({ auth, onLogin, onOpenProfile, onOpenAdmin, onLogout }) {
  const [avatarFailed, setAvatarFailed] = useState(false);
  if (!auth || auth.status === 'loading') return null;

  if (auth.user) {
    const name = auth.user.display_name;
    const isAdmin = auth.user.role === 'owner' || auth.user.role === 'admin';
    return (
      <div className="sidebar-account">
        {auth.user.avatar_url && !avatarFailed ? (
          <img
            className="sidebar-account-avatar"
            src={auth.user.avatar_url}
            alt=""
            referrerPolicy="no-referrer"
            onError={() => setAvatarFailed(true)}
          />
        ) : (
          <span className="sidebar-account-avatar sidebar-account-initials" aria-hidden="true">
            {initialsOf(name)}
          </span>
        )}
        <span className="sidebar-account-text">
          <span className="sidebar-account-name-row">
            <span className="sidebar-account-name" title={name}>{name}</span>
            {isAdmin && (
              <span className="sidebar-account-role" title={auth.user.role === 'owner' ? 'Admin chính' : 'Admin phụ'}>
                Admin
              </span>
            )}
          </span>
          {auth.user.auth_provider === 'local' ? (
            <span className="sidebar-account-email" title={`@${auth.user.username}`}>@{auth.user.username}</span>
          ) : (
            auth.user.email && (
              <span className="sidebar-account-email" title={auth.user.email}>{auth.user.email}</span>
            )
          )}
        </span>
        <AccountMenu onOpenProfile={onOpenProfile} onOpenAdmin={isAdmin ? onOpenAdmin : null} onLogout={onLogout} />
      </div>
    );
  }

  return (
    <div className="sidebar-guest">
      <button
        type="button"
        className="sidebar-login-btn"
        onClick={() => onLogin('login')}
        disabled={!auth.loginAvailable}
        title={auth.loginAvailable ? undefined : 'Đăng nhập chưa được cấu hình'}
      >
        <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2" aria-hidden="true">
          <path strokeLinecap="round" strokeLinejoin="round" d="M15 3h4a2 2 0 012 2v14a2 2 0 01-2 2h-4M10 17l5-5-5-5M15 12H3" />
        </svg>
        Đăng nhập
      </button>
      {auth.signupAvailable && (
        <button type="button" className="sidebar-signup-btn" onClick={() => onLogin('register')}>
          Đăng ký
        </button>
      )}
    </div>
  );
}

export default function Sidebar({
  sessions,
  activeSessionId,
  sidebarOpen,
  backendOnline = true,
  connectionStatus = null,
  onNewChat,
  onSelectSession,
  onRenameSession,
  onHideSession,
  onDeleteSession,
  onClearLocalHistory,
  historyHidden = false,
  historyHiddenAt = null,
  onHideAllSessions,
  onShowHistory,
  onDeleteAllSessions,
  onToggleSidebar,
  auth = null,
  onLogin,
  onOpenProfile,
  onOpenAdmin,
  onLogout,
}) {
  const [menuOpenForId, setMenuOpenForId] = useState(null);
  const [menuOpensUp, setMenuOpensUp] = useState(false);
  const [renamingId, setRenamingId] = useState(null);
  const [renameDraft, setRenameDraft] = useState('');
  const [historyMenuOpen, setHistoryMenuOpen] = useState(false);
  const historyMenuRef = useRef(null);
  const renameInputRef = useRef(null);

  const visibleSessions = sessions
    .filter((s) => !s.hidden && (!historyHiddenAt || s.createdAt > historyHiddenAt))
    .sort((a, b) => b.updatedAt - a.updatedAt);
  const hasVisibleStoredSessions = sessions.some((s) => !s.hidden);
  const connectionState = resolveConnectionState(connectionStatus, backendOnline);
  // Chỉ hiện ô báo khi mất kết nối hẳn (kèm nút xóa lịch sử cục bộ). Trạng thái đang
  // kiểm tra hay "kết nối hạn chế" đã có nút trạng thái gọn ở góc màn hình (ConnectionStatus).
  const showConnectionBanner = connectionState === 'disconnected';
  const connectionMessage =
    connectionStatus?.message || 'Đang dùng lịch sử cục bộ vì chưa kết nối backend.';

  useEffect(() => {
    if (!historyMenuOpen && !menuOpenForId) return;

    const handlePointerDown = (event) => {
      if (historyMenuOpen && historyMenuRef.current && !historyMenuRef.current.contains(event.target)) {
        setHistoryMenuOpen(false);
      }
      if (menuOpenForId && !event.target.closest?.('.session-item-wrapper')) {
        setMenuOpenForId(null);
      }
    };

    const handleKeyDown = (event) => {
      if (event.key === 'Escape') {
        setHistoryMenuOpen(false);
        setMenuOpenForId(null);
      }
    };

    document.addEventListener('pointerdown', handlePointerDown);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('pointerdown', handlePointerDown);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [historyMenuOpen, menuOpenForId]);

  useEffect(() => {
    if (renamingId && renameInputRef.current) {
      renameInputRef.current.focus();
      renameInputRef.current.select();
    }
  }, [renamingId]);

  const startRename = (e, id) => {
    e.stopPropagation();
    setMenuOpenForId(null);
    const session = sessions.find((s) => s.id === id);
    if (!session) return;
    setRenamingId(id);
    setRenameDraft(session.title || '');
  };

  const commitRename = (id) => {
    const trimmed = renameDraft.trim();
    const session = sessions.find((s) => s.id === id);
    setRenamingId(null);
    if (trimmed && session && trimmed !== session.title) {
      onRenameSession(id, trimmed);
    }
  };

  const handleHide = (e, id) => {
    e.stopPropagation();
    setMenuOpenForId(null);
    onHideSession(id);
  };

  // App hiện hộp xác nhận trước khi xoá hẳn (không hoàn tác được).
  const handleDelete = (e, session) => {
    e.stopPropagation();
    setMenuOpenForId(null);
    onDeleteSession(session.id);
  };

  const handleHistoryAction = (action) => {
    setHistoryMenuOpen(false);
    action();
  };

  return (
    <aside
      className={`sidebar ${sidebarOpen ? 'sidebar-open' : 'sidebar-closed'}`}
      aria-label="Lịch sử chat"
      inert={!sidebarOpen || undefined}
    >
      {/* App Title & Subtitle */}
      <div className="sidebar-header">
        <div className="sidebar-brand-row">
          <div className="sidebar-brand-copy">
            <h1 className="sidebar-title">Acne Advisor AI</h1>
          </div>
          <button
            type="button"
            className="sidebar-inline-toggle-btn"
            onClick={onToggleSidebar}
            aria-label="Ẩn thanh lịch sử chat"
            title="Ẩn lịch sử chat"
          >
            <svg width="18" height="18" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth="2"
                d="M4 6h16M4 12h16M4 18h16"
              />
            </svg>
          </button>
        </div>
      </div>

      {/* New chat button */}
      <div className="sidebar-new-chat">
        <button className="new-chat-btn" onClick={onNewChat} type="button">
          <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M12 4v16m8-8H4" />
          </svg>
          Đoạn chat mới
        </button>
      </div>

      {/* Chat history list */}
      <div className="sidebar-history">
        <div className="sidebar-history-header">
          <div className="sidebar-history-label">Lịch sử chat</div>
          <div className="sidebar-history-menu" ref={historyMenuRef}>
            <button
              type="button"
              className={`sidebar-history-menu-btn ${historyMenuOpen ? 'sidebar-history-menu-btn-active' : ''}`}
              onClick={() => {
                setMenuOpenForId(null);
                setHistoryMenuOpen((open) => !open);
              }}
              aria-haspopup="menu"
              aria-expanded={historyMenuOpen}
              aria-label="Mở tùy chọn lịch sử chat"
              title="Tùy chọn lịch sử chat"
            >
              <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth="2"
                  d="M5 12h.01M12 12h.01M19 12h.01"
                />
              </svg>
            </button>
            {historyMenuOpen && (
              <div className="sidebar-history-dropdown" role="menu">
                {historyHidden ? (
                  <button
                    type="button"
                    className="sidebar-history-dropdown-item"
                    onClick={() => handleHistoryAction(onShowHistory)}
                    role="menuitem"
                  >
                    Hiện lại lịch sử
                  </button>
                ) : (
                  <button
                    type="button"
                    className="sidebar-history-dropdown-item"
                    onClick={() => handleHistoryAction(onHideAllSessions)}
                    disabled={!hasVisibleStoredSessions}
                    role="menuitem"
                  >
                    Ẩn tất cả
                  </button>
                )}
                <button
                  type="button"
                  className="sidebar-history-dropdown-item sidebar-history-dropdown-item-danger"
                  onClick={() => handleHistoryAction(onDeleteAllSessions)}
                  disabled={sessions.length === 0}
                  role="menuitem"
                >
                  Xoá tất cả
                </button>
              </div>
            )}
          </div>
        </div>
        <div className="sidebar-sessions-list">
          {visibleSessions.map((session) => (
            <div key={session.id} className="session-item-wrapper">
              {renamingId === session.id ? (
                <input
                  ref={renameInputRef}
                  type="text"
                  className="session-rename-input"
                  value={renameDraft}
                  maxLength={120}
                  aria-label="Đổi tên đoạn chat"
                  onChange={(e) => setRenameDraft(e.target.value)}
                  onBlur={() => commitRename(session.id)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault();
                      commitRename(session.id);
                    } else if (e.key === 'Escape') {
                      e.preventDefault();
                      setRenamingId(null);
                    }
                  }}
                />
              ) : (
                <>
                  <button
                    type="button"
                    className={`session-item ${activeSessionId === session.id ? 'session-item-active' : ''}`}
                    onClick={() => onSelectSession(session.id)}
                    onDoubleClick={(e) => startRename(e, session.id)}
                    title={session.title}
                    aria-current={activeSessionId === session.id ? 'page' : undefined}
                  >
                    {session.title}
                  </button>
                  <button
                    type="button"
                    className={`session-menu-btn ${
                      menuOpenForId === session.id || activeSessionId === session.id
                        ? 'session-menu-btn-visible'
                        : ''
                    }`}
                    onClick={(e) => {
                      e.stopPropagation();
                      if (menuOpenForId !== session.id) {
                        // Đoạn chat sát mép dưới vùng cuộn thì mở menu lên trên để không bị khuất.
                        const trigger = e.currentTarget.getBoundingClientRect();
                        const area = e.currentTarget.closest('.sidebar-history')?.getBoundingClientRect();
                        const spaceBelow = (area?.bottom ?? window.innerHeight) - trigger.bottom;
                        const spaceAbove = trigger.top - (area?.top ?? 0);
                        setMenuOpensUp(spaceBelow < SESSION_MENU_HEIGHT && spaceAbove > spaceBelow);
                      }
                      setMenuOpenForId(menuOpenForId === session.id ? null : session.id);
                    }}
                    title="Tùy chọn"
                    aria-label={`Tùy chọn cho ${session.title}`}
                    aria-haspopup="menu"
                    aria-expanded={menuOpenForId === session.id}
                  >
                    <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                      <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        strokeWidth="2"
                        d="M5 12h.01M12 12h.01M19 12h.01M6 12a1 1 0 11-2 0 1 1 0 012 0zm7 0a1 1 0 11-2 0 1 1 0 012 0zm7 0a1 1 0 11-2 0 1 1 0 012 0z"
                      />
                    </svg>
                  </button>
                </>
              )}

              {/* Dropdown menu */}
              {menuOpenForId === session.id && (
                <div className={`session-dropdown ${menuOpensUp ? 'session-dropdown-up' : ''}`} role="menu">
                  <button type="button" className="dropdown-item" onClick={(e) => startRename(e, session.id)} role="menuitem">
                    <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                      <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        strokeWidth="2"
                        d="M15.232 5.232l3.536 3.536m-2.036-5.036a2.5 2.5 0 113.536 3.536L6.5 21.036H3v-3.572L16.732 3.732z"
                      />
                    </svg>
                    Đổi tên
                  </button>
                  <button type="button" className="dropdown-item" onClick={(e) => handleHide(e, session.id)} role="menuitem">
                    <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                      <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        strokeWidth="2"
                        d="M13.875 18.825A10.05 10.05 0 0112 19c-4.478 0-8.268-2.943-9.543-7a9.97 9.97 0 011.563-3.029m5.858.908a3 3 0 114.243 4.243M9.878 9.878l4.242 4.242M9.88 9.88l-3.29-3.29m7.532 7.532l3.29 3.29M3 3l3.59 3.59m0 0A9.953 9.953 0 0112 5c4.478 0 8.268 2.943 9.543 7a10.025 10.025 0 01-4.132 5.411m0 0L21 21"
                      />
                    </svg>
                    Ẩn khỏi lịch sử
                  </button>
                  <div className="dropdown-divider" role="separator" />
                  <button
                    type="button"
                    className="dropdown-item dropdown-item-danger"
                    onClick={(e) => handleDelete(e, session)}
                    role="menuitem"
                  >
                    <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" aria-hidden="true">
                      <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        strokeWidth="2"
                        d="M19 7l-.87 12.14A2 2 0 0116.13 21H7.87a2 2 0 01-1.99-1.86L5 7m5 4v6m4-6v6M4 7h16M9 7V4a1 1 0 011-1h4a1 1 0 011 1v3"
                      />
                    </svg>
                    Xoá đoạn chat
                  </button>
                </div>
              )}
            </div>
          ))}
          {visibleSessions.length === 0 && (
            <div className="sidebar-empty">
              {historyHidden ? 'Đã ẩn lịch sử chat' : 'Chưa có lịch sử chat'}
            </div>
          )}
        </div>
      </div>

      {/* Offline banner */}
      {showConnectionBanner && (
        <div className="sidebar-offline-banner">
          <svg width="14" height="14" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth="2"
              d="M12 9v2m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"
            />
          </svg>
          <span>{connectionMessage}</span>
          {onClearLocalHistory && (
            <button
              type="button"
              className="sidebar-offline-clear"
              onClick={onClearLocalHistory}
            >
              Xoá lịch sử cục bộ
            </button>
          )}
        </div>
      )}
      <AccountPanel
        auth={auth}
        onLogin={onLogin}
        onOpenProfile={onOpenProfile}
        onOpenAdmin={onOpenAdmin}
        onLogout={onLogout}
      />
    </aside>
  );
}
