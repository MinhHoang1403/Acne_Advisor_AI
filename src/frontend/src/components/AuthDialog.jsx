import { useEffect, useId, useRef, useState } from 'react';
import RecoveryCodePanel from './RecoveryCodePanel.jsx';
import {
  authErrorField,
  authErrorMessage,
  loginWithPassword,
  recoverAccount,
  registerAccount,
} from '../api/authApi.js';
import {
  EMAIL_MAX_CHARS,
  PASSWORD_MAX_CHARS,
  PASSWORD_MIN_CHARS,
  USERNAME_HINT,
  USERNAME_MAX_CHARS,
  passwordLength,
  validateNewPassword,
  validateOptionalEmail,
  validateRecoveryCode,
  validateUsername,
} from '../utils/authFields.js';

// Hộp thoại tài khoản: Đăng nhập / Đăng ký (hai tab), Quên mật khẩu và màn hình hiện mã
// khôi phục. Kiểm tra phía trình duyệt chỉ để báo sớm; server kiểm tra lại mọi thứ.
// Ô nhập dùng autocomplete chuẩn và cho dán để trình quản lý mật khẩu hoạt động
// (NIST SP 800-63B-4 §3.1.1.2; WCAG 2.2 SC 3.3.8 Accessible Authentication).

const TITLES = {
  login: 'Đăng nhập',
  register: 'Tạo tài khoản',
  recover: 'Đặt lại mật khẩu',
};

function PasswordField({ id, label, value, onChange, autoComplete, error, hint, inputRef, describedBy }) {
  const [visible, setVisible] = useState(false);
  const hintId = `${id}-hint`;
  const errorId = `${id}-error`;
  const ids = [hint ? hintId : null, error ? errorId : null, describedBy].filter(Boolean).join(' ') || undefined;
  return (
    <div className="profile-field">
      <label htmlFor={id} className="profile-label">{label}</label>
      <div className="auth-password">
        <input
          ref={inputRef}
          id={id}
          type={visible ? 'text' : 'password'}
          className="profile-input"
          value={value}
          onChange={onChange}
          autoComplete={autoComplete}
          maxLength={1024}
          spellCheck={false}
          autoCapitalize="off"
          aria-invalid={error ? 'true' : undefined}
          aria-describedby={ids}
        />
        <button
          type="button"
          className="auth-reveal"
          onClick={() => setVisible((prev) => !prev)}
          aria-label={visible ? 'Ẩn mật khẩu' : 'Hiện mật khẩu'}
          aria-pressed={visible}
        >
          {visible ? (
            <svg width="18" height="18" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" d="M3 3l18 18M10.6 10.6a2 2 0 002.8 2.8M9.9 5.1A9.8 9.8 0 0112 5c5 0 9 4.5 10 7-.4 1-1.2 2.3-2.4 3.5M6.3 6.3C4.2 7.7 2.6 9.8 2 12c1 2.5 5 7 10 7 1.8 0 3.4-.5 4.8-1.3" />
            </svg>
          ) : (
            <svg width="18" height="18" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" d="M2 12c1-2.5 5-7 10-7s9 4.5 10 7c-1 2.5-5 7-10 7S3 14.5 2 12z" />
              <circle cx="12" cy="12" r="3" />
            </svg>
          )}
        </button>
      </div>
      {hint && <p id={hintId} className="profile-hint">{hint}</p>}
      {error && <p id={errorId} className="auth-field-error">{error}</p>}
    </div>
  );
}

function TextField({ id, label, optional, error, hint, inputRef, ...inputProps }) {
  const hintId = `${id}-hint`;
  const errorId = `${id}-error`;
  const ids = [hint ? hintId : null, error ? errorId : null].filter(Boolean).join(' ') || undefined;
  return (
    <div className="profile-field">
      <label htmlFor={id} className="profile-label">
        {label}
        {optional && <span className="auth-optional"> (không bắt buộc)</span>}
      </label>
      <input
        ref={inputRef}
        id={id}
        className="profile-input"
        aria-invalid={error ? 'true' : undefined}
        aria-describedby={ids}
        spellCheck={false}
        autoCapitalize="off"
        {...inputProps}
      />
      {hint && <p id={hintId} className="profile-hint">{hint}</p>}
      {error && <p id={errorId} className="auth-field-error">{error}</p>}
    </div>
  );
}

function GoogleButton({ onClick }) {
  return (
    <button type="button" className="auth-google" onClick={onClick}>
      <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true">
        <path fill="#4285F4" d="M22.6 12.2c0-.8-.1-1.5-.2-2.2H12v4.2h5.9a5 5 0 01-2.2 3.3v2.7h3.6c2.1-1.9 3.3-4.8 3.3-8z" />
        <path fill="#34A853" d="M12 23c3 0 5.5-1 7.3-2.7l-3.6-2.7c-1 .7-2.2 1.1-3.7 1.1-2.9 0-5.3-1.9-6.2-4.5H2.1v2.8A11 11 0 0012 23z" />
        <path fill="#FBBC05" d="M5.8 14.2a6.6 6.6 0 010-4.3V7.1H2.1a11 11 0 000 9.9l3.7-2.8z" />
        <path fill="#EA4335" d="M12 5.4c1.6 0 3.1.6 4.2 1.7l3.2-3.2A11 11 0 002.1 7.1l3.7 2.8C6.7 7.3 9.1 5.4 12 5.4z" />
      </svg>
      Tiếp tục với Google
    </button>
  );
}

export default function AuthDialog({
  initialMode = 'login',
  googleAvailable,
  signupAvailable,
  claimSession,
  onGoogle,
  onSignedIn,
  onClose,
}) {
  const uid = useId();
  const [mode, setMode] = useState(initialMode === 'register' && !signupAvailable ? 'login' : initialMode);
  const [fields, setFields] = useState({ username: '', password: '', email: '', code: '' });
  const [errors, setErrors] = useState({});
  const [formError, setFormError] = useState(null);
  const [notice, setNotice] = useState(null);
  const [submitting, setSubmitting] = useState(false);
  // Mã khôi phục vừa cấp: { code, username, after: 'signed-in' | 'recovered', user }.
  const [issued, setIssued] = useState(null);
  const dialogRef = useRef(null);
  const usernameRef = useRef(null);
  const passwordRef = useRef(null);
  const emailRef = useRef(null);
  const codeRef = useRef(null);
  // Chỉ dùng trong handler/effect (không đọc ref trong lúc render).
  const fieldNode = (name) =>
    ({ username: usernameRef, password: passwordRef, email: emailRef, code: codeRef })[name]?.current;
  const formErrorRef = useRef(null);

  const showingCode = Boolean(issued);

  useEffect(() => {
    const previous = document.activeElement;
    return () => previous?.focus?.();
  }, []);

  // Đổi chế độ: đưa focus về ô đầu tiên còn trống.
  useEffect(() => {
    if (showingCode) return;
    (mode === 'login' && fields.username ? passwordRef : usernameRef).current?.focus();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, showingCode]);

  useEffect(() => {
    const handleKey = (event) => {
      // Đang hiện mã khôi phục thì không cho Escape đóng mất mã chưa lưu.
      if (event.key === 'Escape' && !showingCode) onClose();
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [onClose, showingCode]);

  const update = (name) => (event) => {
    const { value } = event.target;
    setFields((prev) => ({ ...prev, [name]: value }));
    if (errors[name]) setErrors((prev) => ({ ...prev, [name]: null }));
  };

  const switchMode = (next) => {
    setMode(next);
    setErrors({});
    setFormError(null);
    setNotice(null);
    setFields((prev) => ({ ...prev, password: '', code: '' }));
  };

  const validate = () => {
    const next = {};
    if (mode === 'login') {
      if (!fields.username.trim()) next.username = 'Nhập tên đăng nhập.';
      if (!fields.password) next.password = 'Nhập mật khẩu.';
    } else {
      next.username = validateUsername(fields.username);
      next.password = validateNewPassword(fields.password);
      if (mode === 'register') next.email = validateOptionalEmail(fields.email);
      if (mode === 'recover') next.code = validateRecoveryCode(fields.code);
    }
    return Object.fromEntries(Object.entries(next).filter(([, value]) => value));
  };

  const focusFirstError = (fieldErrors) => {
    const order = ['username', 'code', 'password', 'email'];
    const first = order.find((name) => fieldErrors[name]);
    if (first) fieldNode(first)?.focus();
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    if (submitting) return;
    setFormError(null);
    setNotice(null);
    const fieldErrors = validate();
    setErrors(fieldErrors);
    if (Object.keys(fieldErrors).length > 0) {
      focusFirstError(fieldErrors);
      return;
    }
    setSubmitting(true);
    const username = fields.username.trim();
    try {
      if (mode === 'login') {
        const result = await loginWithPassword({ username, password: fields.password, claimSession });
        onSignedIn(result.user);
      } else if (mode === 'register') {
        const result = await registerAccount({
          username,
          password: fields.password,
          email: fields.email.trim(),
          claimSession,
        });
        setIssued({ code: result.recovery_code, username: result.user.username, after: 'signed-in', user: result.user });
      } else {
        const result = await recoverAccount({ username, code: fields.code, newPassword: fields.password });
        setIssued({ code: result.recovery_code, username: result.username || username, after: 'recovered' });
      }
    } catch (error) {
      const message = authErrorMessage(error);
      const field = authErrorField(error);
      const node = field ? fieldNode(field) : null;
      if (node) {
        setErrors({ [field]: message });
        node.focus();
      } else {
        setFormError(message);
        setTimeout(() => formErrorRef.current?.focus(), 0);
      }
      if (mode !== 'register') setFields((prev) => ({ ...prev, password: '' }));
    } finally {
      setSubmitting(false);
    }
  };

  const finishCode = () => {
    const done = issued;
    setIssued(null);
    if (done.after === 'signed-in') {
      onSignedIn(done.user);
      return;
    }
    setMode('login');
    setErrors({});
    setFields((prev) => ({ ...prev, username: done.username, password: '', code: '' }));
    setNotice('Đã đặt lại mật khẩu và đăng xuất mọi thiết bị. Hãy đăng nhập bằng mật khẩu mới.');
  };

  const titleId = `${uid}-title`;
  const tabs = signupAvailable && mode !== 'recover';
  const length = passwordLength(fields.password);

  return (
    <div
      className="profile-backdrop"
      onMouseDown={(event) => event.target === event.currentTarget && !showingCode && onClose()}
    >
      <div ref={dialogRef} className="profile-dialog auth-dialog" role="dialog" aria-modal="true" aria-labelledby={titleId}>
        {showingCode ? (
          <RecoveryCodePanel
            titleId={titleId}
            title={issued.after === 'signed-in' ? 'Lưu mã khôi phục của bạn' : 'Mã khôi phục mới'}
            description={
              issued.after === 'signed-in'
                ? 'Tài khoản đã được tạo. Đây là cách duy nhất để lấy lại tài khoản nếu bạn quên mật khẩu.'
                : 'Mã cũ đã hết hiệu lực. Lưu mã mới này để dùng nếu lại quên mật khẩu.'
            }
            username={issued.username}
            code={issued.code}
            note="Mã chỉ hiện một lần. Ai có mã đều đặt lại được mật khẩu của bạn, nên đừng chia sẻ."
            doneLabel={issued.after === 'signed-in' ? 'Bắt đầu trò chuyện' : 'Tiếp tục đăng nhập'}
            onDone={finishCode}
          />
        ) : (
          <>
            <header className="auth-header">
              <div>
                <h2 id={titleId} className="auth-title">{TITLES[mode]}</h2>
                <p className="auth-subtitle">
                  {mode === 'recover'
                    ? 'Dùng mã khôi phục đã lưu khi đăng ký, hoặc mã do quản trị viên cấp.'
                    : 'Lưu lịch sử trò chuyện và hỏi không giới hạn lượt khách.'}
                </p>
              </div>
              <button type="button" className="profile-close" onClick={onClose} aria-label="Đóng">
                <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" aria-hidden="true">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M6 6l12 12M18 6L6 18" />
                </svg>
              </button>
            </header>

            {tabs && (
              <div className="auth-tabs" role="group" aria-label="Chọn đăng nhập hoặc đăng ký">
                {['login', 'register'].map((item) => (
                  <button
                    key={item}
                    type="button"
                    className={`auth-tab ${mode === item ? 'auth-tab-active' : ''}`}
                    aria-pressed={mode === item}
                    onClick={() => mode !== item && switchMode(item)}
                  >
                    {item === 'login' ? 'Đăng nhập' : 'Đăng ký'}
                  </button>
                ))}
              </div>
            )}

            <form className="auth-form" onSubmit={handleSubmit} noValidate>
              {notice && <p className="auth-notice" role="status">{notice}</p>}
              {formError && (
                <p ref={formErrorRef} tabIndex={-1} className="auth-form-error" role="alert">{formError}</p>
              )}

              <TextField
                id={`${uid}-username`}
                inputRef={usernameRef}
                label="Tên đăng nhập"
                value={fields.username}
                onChange={update('username')}
                autoComplete="username"
                maxLength={mode === 'login' ? 64 : USERNAME_MAX_CHARS}
                error={errors.username}
                hint={mode === 'register' ? USERNAME_HINT : null}
              />

              {mode === 'recover' && (
                <TextField
                  id={`${uid}-code`}
                  inputRef={codeRef}
                  label="Mã khôi phục"
                  value={fields.code}
                  onChange={update('code')}
                  autoComplete="one-time-code"
                  placeholder="XXXX-XXXX-XXXX-XXXX-XXXX"
                  maxLength={40}
                  className="profile-input auth-code-input"
                  error={errors.code}
                />
              )}

              <PasswordField
                id={`${uid}-password`}
                inputRef={passwordRef}
                label={mode === 'login' ? 'Mật khẩu' : 'Mật khẩu mới'}
                value={fields.password}
                onChange={update('password')}
                autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
                error={errors.password}
                hint={
                  mode === 'login'
                    ? null
                    : `${length}/${PASSWORD_MIN_CHARS} ký tự tối thiểu, tối đa ${PASSWORD_MAX_CHARS}. Nên dùng một câu dễ nhớ; không cần ký tự đặc biệt.`
                }
              />

              {mode === 'register' && (
                <TextField
                  id={`${uid}-email`}
                  inputRef={emailRef}
                  label="Email"
                  optional
                  type="email"
                  value={fields.email}
                  onChange={update('email')}
                  autoComplete="email"
                  maxLength={EMAIL_MAX_CHARS}
                  error={errors.email}
                  hint="Chỉ để hiển thị; hệ thống không gửi thư và không dùng email để lấy lại mật khẩu."
                />
              )}

              {mode === 'login' && (
                <button type="button" className="auth-link auth-forgot" onClick={() => switchMode('recover')}>
                  Quên mật khẩu?
                </button>
              )}

              <button type="submit" className="auth-primary" disabled={submitting} aria-busy={submitting}>
                {submitting
                  ? 'Đang xử lý…'
                  : mode === 'login'
                    ? 'Đăng nhập'
                    : mode === 'register'
                      ? 'Tạo tài khoản'
                      : 'Đặt lại mật khẩu'}
              </button>

              {mode === 'recover' && (
                <button type="button" className="auth-link auth-back" onClick={() => switchMode('login')}>
                  Quay lại đăng nhập
                </button>
              )}
              {mode === 'register' && (
                <p className="auth-fineprint">
                  Sau khi tạo, bạn sẽ nhận một mã khôi phục. Hãy lưu lại: không có email thì đó là cách lấy lại tài khoản.
                </p>
              )}
            </form>

            {googleAvailable && mode !== 'recover' && (
              <div className="auth-alt">
                <span className="auth-divider">hoặc</span>
                <GoogleButton onClick={onGoogle} />
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
