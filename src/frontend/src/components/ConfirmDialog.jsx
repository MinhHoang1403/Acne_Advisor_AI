import { useEffect, useRef } from 'react';

// Hộp xác nhận cho thao tác không hoàn tác được (xoá đoạn chat, xoá lịch sử), cùng phong
// cách với hộp Thông tin cá nhân. Focus mặc định vào nút "Huỷ" để Enter không xoá nhầm.
// `tone="neutral"` dùng cho thao tác không xoá dữ liệu (vd cấp mã đặt lại): nút đen, biểu tượng khoá.
export default function ConfirmDialog({ title, message, confirmLabel = 'Xoá', tone = 'danger', onConfirm, onCancel }) {
  const cancelRef = useRef(null);

  useEffect(() => {
    const previous = document.activeElement;
    cancelRef.current?.focus();
    const handleKey = (event) => {
      if (event.key === 'Escape') onCancel();
    };
    window.addEventListener('keydown', handleKey);
    return () => {
      window.removeEventListener('keydown', handleKey);
      previous?.focus?.();
    };
  }, [onCancel]);

  return (
    <div className="profile-backdrop" onMouseDown={(event) => event.target === event.currentTarget && onCancel()}>
      <div
        className="confirm-dialog"
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="confirm-title"
        aria-describedby="confirm-message"
      >
        <div className={`confirm-icon ${tone === 'neutral' ? 'confirm-icon-neutral' : ''}`} aria-hidden="true">
          <svg width="20" height="20" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.8">
            {tone === 'neutral' ? (
              <path strokeLinecap="round" strokeLinejoin="round" d="M5 11h14v10H5zM8 11V7a4 4 0 118 0v4" />
            ) : (
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                d="M19 7l-.87 12.14A2 2 0 0116.13 21H7.87a2 2 0 01-1.99-1.86L5 7m5 4v6m4-6v6M4 7h16M9 7V4a1 1 0 011-1h4a1 1 0 011 1v3"
              />
            )}
          </svg>
        </div>
        <h2 id="confirm-title" className="confirm-title">{title}</h2>
        <p id="confirm-message" className="confirm-message">{message}</p>
        <div className="confirm-actions">
          <button ref={cancelRef} type="button" className="profile-cancel" onClick={onCancel}>Huỷ</button>
          <button type="button" className={tone === 'neutral' ? 'profile-save' : 'confirm-danger'} onClick={onConfirm}>
            {confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}
