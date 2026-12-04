// Thông báo lỗi của request hiện tại: nằm thẳng hàng với cột chat, có nút × để người dùng tự tắt.
export default function ErrorNotice({ message, onDismiss }) {
  return (
    <div className="chat-error" role="alert">
      <svg
        className="chat-error-icon"
        width="18"
        height="18"
        fill="none"
        viewBox="0 0 24 24"
        stroke="currentColor"
        aria-hidden="true"
      >
        <path
          strokeLinecap="round"
          strokeLinejoin="round"
          strokeWidth="2"
          d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"
        />
      </svg>
      <p className="chat-error-text">{message}</p>
      {onDismiss && (
        <button type="button" className="chat-error-dismiss" onClick={onDismiss} aria-label="Đóng thông báo lỗi">
          <svg width="14" height="14" fill="none" viewBox="0 0 24 24" stroke="currentColor" aria-hidden="true">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2.2" d="M6 6l12 12M18 6L6 18" />
          </svg>
        </button>
      )}
    </div>
  );
}
