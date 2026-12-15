import { useEffect, useRef, useState } from 'react';
import { recoveryCodeFileText } from '../utils/authFields.js';

// Hiện mã khôi phục / mã đặt lại đúng một lần, kèm Sao chép và Tải tệp. Dùng chung cho:
// sau khi đăng ký, sau khi khôi phục, tạo mã mới trong hồ sơ và admin cấp mã đặt lại.
// Server chỉ giữ bản băm nên đóng khung này là không xem lại được mã.
export default function RecoveryCodePanel({
  titleId,
  title,
  description,
  username,
  code,
  note,
  requireAck = true,
  doneLabel = 'Xong',
  onDone,
}) {
  const [copied, setCopied] = useState(false);
  const [acknowledged, setAcknowledged] = useState(!requireAck);
  const codeRef = useRef(null);

  useEffect(() => {
    codeRef.current?.focus();
  }, []);

  useEffect(() => {
    if (!copied) return undefined;
    const timer = setTimeout(() => setCopied(false), 2500);
    return () => clearTimeout(timer);
  }, [copied]);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
    } catch {
      // Trình duyệt chặn clipboard: bôi đen mã để người dùng tự sao chép.
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(codeRef.current);
      selection.removeAllRanges();
      selection.addRange(range);
    }
  };

  const download = () => {
    const blob = new Blob([recoveryCodeFileText(username, code)], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `acne-advisor-ma-khoi-phuc-${username}.txt`;
    link.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="auth-code-panel">
      <span className="auth-code-icon" aria-hidden="true">
        <svg width="22" height="22" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.8">
          <rect x="4" y="10" width="16" height="11" rx="2" />
          <path strokeLinecap="round" d="M8 10V7a4 4 0 118 0v3" />
        </svg>
      </span>
      <div>
        <h2 id={titleId} className="auth-title">{title}</h2>
        {description && <p className="auth-subtitle">{description}</p>}
      </div>
      <p ref={codeRef} tabIndex={-1} className="auth-code">{code}</p>
      <div className="auth-code-actions">
        <button type="button" className="auth-secondary" onClick={copy}>
          <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2" aria-hidden="true">
            <rect x="9" y="9" width="12" height="12" rx="2" />
            <path d="M5 15V5a2 2 0 012-2h10" />
          </svg>
          {copied ? 'Đã sao chép' : 'Sao chép'}
        </button>
        <button type="button" className="auth-secondary" onClick={download}>
          <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2" aria-hidden="true">
            <path strokeLinecap="round" strokeLinejoin="round" d="M12 3v12M7 10l5 5 5-5M5 21h14" />
          </svg>
          Tải tệp .txt
        </button>
      </div>
      <span className="auth-sr-only" role="status" aria-live="polite">{copied ? 'Đã sao chép mã' : ''}</span>
      {note && <p className="auth-note">{note}</p>}
      {requireAck && (
        <label className="auth-check">
          <input type="checkbox" checked={acknowledged} onChange={(event) => setAcknowledged(event.target.checked)} />
          Tôi đã lưu mã ở nơi an toàn
        </label>
      )}
      <button type="button" className="auth-primary" disabled={!acknowledged} onClick={onDone}>
        {doneLabel}
      </button>
    </div>
  );
}
