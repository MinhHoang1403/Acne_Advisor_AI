import { useCallback, useEffect, useState } from 'react';
import { fetchNegativeFeedback } from '../api/adminApi.js';
import { formatDateTime, formatNumber } from '../utils/adminFormat.js';

// Các câu trả lời bị đánh giá 👎 gần nhất: câu hỏi, trích câu trả lời và ghi chú. Không hiện
// danh tính người đánh giá. Dùng để chọn ca đưa vào bộ đánh giá phát triển.
export default function FeedbackPanel() {
  const [items, setItems] = useState(null);
  const [error, setError] = useState(null);

  const load = useCallback(async () => {
    try {
      setItems(await fetchNegativeFeedback());
      setError(null);
    } catch (err) {
      setError(err.message || 'Không tải được phản hồi.');
    }
  }, []);

  useEffect(() => {
    const timer = setTimeout(load, 0);
    return () => clearTimeout(timer);
  }, [load]);

  if (error && !items) {
    return (
      <div className="admin-empty" role="alert">
        <p>{error}</p>
        <button type="button" className="admin-btn" onClick={load}>Thử lại</button>
      </div>
    );
  }
  if (!items) return <div className="admin-loading" aria-live="polite">Đang tải phản hồi…</div>;

  return (
    <div className="admin-panel">
      <div className="admin-toolbar">
        <p className="admin-summary">
          <strong>{formatNumber(items.length)}</strong> câu trả lời bị đánh giá chưa tốt gần nhất
        </p>
        <button type="button" className="admin-btn" onClick={load}>Tải lại</button>
      </div>

      <ul className="admin-list" aria-label="Câu trả lời bị đánh giá chưa tốt">
        {items.map((item) => (
          <li key={item.request_id} className="admin-row feedback-row">
            <div className="admin-row-main">
              <p className="feedback-question">{item.question || 'Không còn câu hỏi gốc'}</p>
              <p className="feedback-answer">{item.answer}</p>
              {item.comment && <p className="feedback-comment">Góp ý: {item.comment}</p>}
              <p className="admin-row-meta">
                <span>{formatDateTime(item.updated_at)}</span>
                <span className="admin-dot" aria-hidden="true">·</span>
                <span className="feedback-request" title="Mã request để tra trace">{item.request_id}</span>
              </p>
            </div>
          </li>
        ))}
        {items.length === 0 && <li className="admin-empty-row">Chưa có câu trả lời nào bị đánh giá chưa tốt.</li>}
      </ul>
    </div>
  );
}
