import { useId, useRef, useState } from 'react';
import RecoveryCodePanel from './RecoveryCodePanel.jsx';
import { authErrorMessage, changePassword, regenerateRecoveryCode } from '../api/authApi.js';
import { PASSWORD_MIN_CHARS, passwordLength, validateNewPassword } from '../utils/authFields.js';

// Mục "Bảo mật" trong Thông tin cá nhân, chỉ cho tài khoản riêng: đổi mật khẩu (cần mật
// khẩu hiện tại, đăng xuất các thiết bị khác) và tạo mã khôi phục mới (mã cũ hết hiệu lực).
export default function AccountSecurity({ username, onSessionChanged, onBusyChange }) {
  const uid = useId();
  const [panel, setPanel] = useState(null); // null | 'password' | 'code'
  const [current, setCurrent] = useState('');
  const [next, setNext] = useState('');
  const [error, setError] = useState(null);
  const [message, setMessage] = useState(null);
  const [submitting, setSubmitting] = useState(false);
  const [issuedCode, setIssuedCode] = useState(null);
  const currentRef = useRef(null);

  const open = (name) => {
    setPanel(name);
    setCurrent('');
    setNext('');
    setError(null);
    setMessage(null);
    setTimeout(() => currentRef.current?.focus(), 0);
  };

  const close = () => {
    setPanel(null);
    setCurrent('');
    setNext('');
    setError(null);
  };

  const submit = async () => {
    if (submitting) return;
    if (!current) {
      setError('Nhập mật khẩu hiện tại.');
      currentRef.current?.focus();
      return;
    }
    if (panel === 'password') {
      const problem = validateNewPassword(next);
      if (problem) {
        setError(problem);
        return;
      }
    }
    setSubmitting(true);
    onBusyChange?.(true);
    setError(null);
    try {
      if (panel === 'password') {
        await changePassword({ currentPassword: current, newPassword: next });
        close();
        setMessage('Đã đổi mật khẩu. Các thiết bị khác đã bị đăng xuất.');
        onSessionChanged?.();
      } else {
        const result = await regenerateRecoveryCode(current);
        close();
        setIssuedCode(result.recovery_code);
      }
    } catch (err) {
      setError(err?.code === 'invalid_credentials' ? 'Mật khẩu hiện tại không đúng.' : authErrorMessage(err));
      setCurrent('');
      currentRef.current?.focus();
    } finally {
      setSubmitting(false);
      onBusyChange?.(false);
    }
  };

  // Enter trong ô nhập gửi mục này, không gửi form hồ sơ bên ngoài.
  const handleKeyDown = (event) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      submit();
    }
  };

  if (issuedCode) {
    return (
      <section className="account-security account-security-code" aria-label="Mã khôi phục mới">
        <RecoveryCodePanel
          titleId={`${uid}-code-title`}
          title="Mã khôi phục mới"
          description="Mã cũ đã hết hiệu lực. Lưu mã này để lấy lại tài khoản nếu quên mật khẩu."
          username={username}
          code={issuedCode}
          note="Mã chỉ hiện một lần."
          onDone={() => setIssuedCode(null)}
        />
      </section>
    );
  }

  return (
    <section className="account-security" aria-labelledby={`${uid}-heading`}>
      <h3 id={`${uid}-heading`} className="account-security-title">Bảo mật</h3>
      {message && <p className="profile-status profile-status-ok" role="status">{message}</p>}
      {!panel && (
        <div className="account-security-actions">
          <button type="button" className="profile-cancel" onClick={() => open('password')}>Đổi mật khẩu</button>
          <button type="button" className="profile-cancel" onClick={() => open('code')}>Tạo mã khôi phục mới</button>
        </div>
      )}
      {panel && (
        <div className="account-security-panel">
          <div className="profile-field">
            <label htmlFor={`${uid}-current`} className="profile-label">Mật khẩu hiện tại</label>
            <input
              ref={currentRef}
              id={`${uid}-current`}
              type="password"
              className="profile-input"
              value={current}
              onChange={(event) => setCurrent(event.target.value)}
              onKeyDown={handleKeyDown}
              autoComplete="current-password"
              maxLength={1024}
            />
          </div>
          {panel === 'password' && (
            <div className="profile-field">
              <label htmlFor={`${uid}-new`} className="profile-label">Mật khẩu mới</label>
              <input
                id={`${uid}-new`}
                type="password"
                className="profile-input"
                value={next}
                onChange={(event) => setNext(event.target.value)}
                onKeyDown={handleKeyDown}
                autoComplete="new-password"
                maxLength={1024}
                aria-describedby={`${uid}-new-hint`}
              />
              <p id={`${uid}-new-hint`} className="profile-hint">
                {passwordLength(next)}/{PASSWORD_MIN_CHARS} ký tự tối thiểu. Đổi xong, các thiết bị khác sẽ bị đăng xuất.
              </p>
            </div>
          )}
          {panel === 'code' && (
            <p className="profile-hint">Mã khôi phục cũ sẽ hết hiệu lực ngay khi tạo mã mới.</p>
          )}
          {error && <p className="auth-field-error" role="alert">{error}</p>}
          <div className="account-security-actions">
            <button type="button" className="profile-cancel" onClick={close}>Huỷ</button>
            <button type="button" className="profile-save" onClick={submit} disabled={submitting}>
              {submitting ? 'Đang xử lý…' : panel === 'password' ? 'Đổi mật khẩu' : 'Tạo mã mới'}
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
