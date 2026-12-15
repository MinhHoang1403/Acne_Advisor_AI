import { useEffect, useRef, useState } from 'react';
import AccountSecurity from './AccountSecurity.jsx';
import {
  BIO_MAX_CHARS,
  DISPLAY_NAME_MAX_CHARS,
  GENDER_OPTIONS,
  INTERESTS_MAX_CHARS,
  SKIN_TYPE_OPTIONS,
  buildProfileChanges,
  displayDateToIso,
  isoToDisplayDate,
  profileDraftFrom,
  validateProfileDraft,
} from '../utils/profileFields.js';

// Hộp thông tin cá nhân của chính người đang đăng nhập: xem email/ảnh Google và sửa hồ sơ
// tự khai. Backend lấy danh tính từ cookie phiên, không nhận user_id từ đây. Các trường
// này chỉ để hiển thị trong cài đặt, không được gửi kèm câu hỏi cho trợ lý.
export default function ProfileDialog({ user, onClose, onSave, onSessionChanged }) {
  const [draft, setDraft] = useState(() => profileDraftFrom(user));
  const [saving, setSaving] = useState(false);
  const [status, setStatus] = useState(null);
  const inputRef = useRef(null);
  const dialogRef = useRef(null);
  const datePickerRef = useRef(null);
  const today = new Date().toISOString().slice(0, 10);
  const isLocal = user.auth_provider === 'local';

  // Chỉ focus ô tên khi vừa mở; App render lại sau khi lưu không được kéo con trỏ về.
  useEffect(() => {
    inputRef.current?.focus();
  }, []);

  useEffect(() => {
    const handleKey = (event) => {
      if (event.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [onClose]);

  const validationError = validateProfileDraft(draft);
  const changes = buildProfileChanges(user, draft);
  const unchanged = Object.keys(changes).length === 0;

  const openDatePicker = () => {
    try {
      datePickerRef.current?.showPicker();
    } catch {
      // Trình duyệt cũ không có showPicker: focus ô date gốc để vẫn chọn được bằng bàn phím.
      datePickerRef.current?.focus();
    }
  };

  const update = (name) => (event) => {
    setDraft((prev) => ({ ...prev, [name]: event.target.value }));
    setStatus(null);
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    if (validationError) {
      setStatus({ type: 'error', text: validationError });
      return;
    }
    if (unchanged || saving) return;
    setSaving(true);
    setStatus(null);
    try {
      await onSave(changes);
      // Lưu xong thì rời ô nhập để không còn con trỏ nhấp nháy; focus vẫn ở trong hộp thoại.
      dialogRef.current?.focus();
      setStatus({ type: 'ok', text: 'Đã lưu thông tin cá nhân.' });
    } catch (err) {
      setStatus({ type: 'error', text: err?.message || 'Không lưu được. Vui lòng thử lại.' });
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="profile-backdrop" onMouseDown={(event) => event.target === event.currentTarget && onClose()}>
      <div ref={dialogRef} tabIndex={-1} className="profile-dialog" role="dialog" aria-modal="true" aria-labelledby="profile-title">
        <div className="profile-header">
          {user.avatar_url ? (
            <img className="profile-avatar" src={user.avatar_url} alt="" referrerPolicy="no-referrer" />
          ) : null}
          <div className="profile-heading">
            <h2 id="profile-title" className="profile-title">Thông tin cá nhân</h2>
            {isLocal ? (
              <p className="profile-email">@{user.username}</p>
            ) : (
              user.email && <p className="profile-email">{user.email}</p>
            )}
          </div>
          <button type="button" className="profile-close" onClick={onClose} aria-label="Đóng">
            <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M6 6l12 12M18 6L6 18" />
            </svg>
          </button>
        </div>

        <form onSubmit={handleSubmit} className="profile-form" noValidate>
          <div className="profile-body">
            <div className="profile-field">
              <label htmlFor="profile-display-name" className="profile-label">Tên hiển thị</label>
              <input
                id="profile-display-name"
                ref={inputRef}
                className="profile-input"
                value={draft.display_name}
                maxLength={DISPLAY_NAME_MAX_CHARS}
                onChange={update('display_name')}
                autoComplete="nickname"
              />
              {user.google_name && user.google_name !== draft.display_name.trim() && (
                <p className="profile-hint">Tên trên Google: {user.google_name}</p>
              )}
            </div>

            {isLocal && (
              <div className="profile-field">
                <label htmlFor="profile-email" className="profile-label">
                  Email<span className="auth-optional"> (không bắt buộc)</span>
                </label>
                <input
                  id="profile-email"
                  type="email"
                  className="profile-input"
                  value={draft.email}
                  maxLength={254}
                  onChange={update('email')}
                  autoComplete="email"
                  spellCheck={false}
                  aria-describedby="profile-email-hint"
                />
                <p id="profile-email-hint" className="profile-hint">Chỉ để hiển thị; không dùng để lấy lại mật khẩu.</p>
              </div>
            )}

            <div className="profile-row">
              <div className="profile-field">
                <label htmlFor="profile-birth-date" className="profile-label">Ngày sinh</label>
                {/* Bấm vào ô là mở lịch chọn ngày gốc của trình duyệt; ô hiển thị luôn theo
                    ngày/tháng/năm vì ô date gốc định dạng theo ngôn ngữ trình duyệt. */}
                <div className="profile-date">
                  <input
                    id="profile-birth-date"
                    className="profile-input profile-date-display"
                    value={draft.birth_date}
                    placeholder="dd/mm/yyyy"
                    readOnly
                    onClick={openDatePicker}
                    onKeyDown={(event) => {
                      if (['Enter', ' ', 'ArrowDown'].includes(event.key)) {
                        event.preventDefault();
                        openDatePicker();
                      }
                    }}
                  />
                  <svg className="profile-date-icon" width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
                    <rect x="3" y="5" width="18" height="16" rx="2" />
                    <path strokeLinecap="round" d="M16 3v4M8 3v4M3 10h18" />
                  </svg>
                  <input
                    ref={datePickerRef}
                    type="date"
                    className="profile-date-native"
                    tabIndex={-1}
                    aria-hidden="true"
                    min="1900-01-01"
                    max={today}
                    value={displayDateToIso(draft.birth_date) || ''}
                    onChange={(event) => update('birth_date')({ target: { value: isoToDisplayDate(event.target.value) } })}
                  />
                </div>
              </div>
              <div className="profile-field">
                <label htmlFor="profile-gender" className="profile-label">Giới tính</label>
                <select id="profile-gender" className={`profile-input ${draft.gender ? '' : 'profile-input-placeholder'}`} value={draft.gender} onChange={update('gender')}>
                  <option value="" disabled hidden>Chọn giới tính</option>
                  {GENDER_OPTIONS.map((option) => (
                    <option key={option.value} value={option.value}>{option.label}</option>
                  ))}
                </select>
              </div>
            </div>

            <div className="profile-field">
              <label htmlFor="profile-skin-type" className="profile-label">Loại da</label>
              <select id="profile-skin-type" className={`profile-input ${draft.skin_type ? '' : 'profile-input-placeholder'}`} value={draft.skin_type} onChange={update('skin_type')}>
                <option value="" disabled hidden>Chọn loại da</option>
                {SKIN_TYPE_OPTIONS.map((option) => (
                  <option key={option.value} value={option.value}>{option.label}</option>
                ))}
              </select>
            </div>

            <div className="profile-field">
              <label htmlFor="profile-interests" className="profile-label">Sở thích</label>
              <input
                id="profile-interests"
                className="profile-input"
                value={draft.interests}
                maxLength={INTERESTS_MAX_CHARS}
                onChange={update('interests')}
                placeholder="Ví dụ: chạy bộ, đọc sách, nấu ăn"
              />
            </div>

            <div className="profile-field">
              <label htmlFor="profile-bio" className="profile-label">Giới thiệu bản thân</label>
              <textarea
                id="profile-bio"
                className="profile-input profile-textarea"
                value={draft.bio}
                maxLength={BIO_MAX_CHARS}
                onChange={update('bio')}
                rows={3}
                placeholder="Vài dòng về bạn và thói quen chăm sóc da"
              />
              <p className="profile-hint profile-counter">{draft.bio.length}/{BIO_MAX_CHARS}</p>
            </div>

            {isLocal && <AccountSecurity username={user.username} onSessionChanged={onSessionChanged} />}
          </div>

          <div className="profile-footer">
            <p
              className={`profile-status ${status ? `profile-status-${status.type}` : ''}`}
              role="status"
              aria-live="polite"
            >
              {status?.text || ''}
            </p>
            <div className="profile-actions">
              <button type="button" className="profile-cancel" onClick={onClose}>Đóng</button>
              <button type="submit" className="profile-save" disabled={unchanged || saving}>
                {saving ? 'Đang lưu...' : 'Lưu thay đổi'}
              </button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}
