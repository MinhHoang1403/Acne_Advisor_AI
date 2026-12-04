import { useEffect, useRef, useState } from 'react';

const DISPLAY_NAME_MAX_CHARS = 60;

// Hộp thông tin cá nhân của chính người đang đăng nhập: xem email/ảnh Google, đổi tên
// hiển thị và đăng xuất. Backend lấy danh tính từ cookie phiên, không nhận user_id từ đây.
export default function ProfileDialog({ user, onClose, onSave, onLogout }) {
  const [draft, setDraft] = useState(user.display_name || '');
  const [saving, setSaving] = useState(false);
  const [status, setStatus] = useState(null);
  const inputRef = useRef(null);

  useEffect(() => {
    inputRef.current?.focus();
    const handleKey = (event) => {
      if (event.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [onClose]);

  const trimmed = draft.trim();
  const invalid = !trimmed || trimmed.length > DISPLAY_NAME_MAX_CHARS;
  const unchanged = trimmed === (user.display_name || '');

  const handleSubmit = async (event) => {
    event.preventDefault();
    if (invalid || unchanged || saving) return;
    setSaving(true);
    setStatus(null);
    try {
      await onSave(trimmed);
      setStatus({ type: 'ok', text: 'Đã lưu tên hiển thị.' });
    } catch (err) {
      setStatus({ type: 'error', text: err?.message || 'Không lưu được. Vui lòng thử lại.' });
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="profile-backdrop" onMouseDown={(event) => event.target === event.currentTarget && onClose()}>
      <div className="profile-dialog" role="dialog" aria-modal="true" aria-labelledby="profile-title">
        <div className="profile-header">
          {user.avatar_url ? (
            <img className="profile-avatar" src={user.avatar_url} alt="" referrerPolicy="no-referrer" />
          ) : null}
          <div>
            <h2 id="profile-title" className="profile-title">Thông tin cá nhân</h2>
            {user.email && <p className="profile-email">{user.email}</p>}
          </div>
          <button type="button" className="profile-close" onClick={onClose} aria-label="Đóng">×</button>
        </div>

        <form onSubmit={handleSubmit} className="profile-form">
          <label htmlFor="profile-display-name" className="profile-label">Tên hiển thị</label>
          <input
            id="profile-display-name"
            ref={inputRef}
            className="profile-input"
            value={draft}
            maxLength={DISPLAY_NAME_MAX_CHARS}
            onChange={(event) => setDraft(event.target.value)}
            autoComplete="nickname"
          />
          {user.google_name && user.google_name !== trimmed && (
            <p className="profile-hint">Tên trên Google: {user.google_name}</p>
          )}
          {status && (
            <p className={`profile-status profile-status-${status.type}`} role="status">{status.text}</p>
          )}
          <div className="profile-actions">
            <button type="button" className="profile-logout" onClick={onLogout}>Đăng xuất</button>
            <button type="submit" className="profile-save" disabled={invalid || unchanged || saving}>
              {saving ? 'Đang lưu...' : 'Lưu'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
