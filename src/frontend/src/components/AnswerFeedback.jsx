import { useEffect, useId, useState } from 'react';
import { submitAnswerFeedback } from '../api/chatApi.js';

const COMMENT_MAX_LENGTH = 500;

function ThumbIcon({ down = false }) {
  return (
    <svg
      width="13"
      height="13"
      fill="none"
      viewBox="0 0 24 24"
      stroke="currentColor"
      aria-hidden="true"
      style={down ? { transform: 'rotate(180deg)' } : undefined}
    >
      <path
        strokeLinecap="round"
        strokeLinejoin="round"
        strokeWidth="1.9"
        d="M7 11v9H4a1 1 0 01-1-1v-7a1 1 0 011-1h3zm0 0l4-7a2 2 0 012 2v3h5a2 2 0 012 2.3l-1.2 7A2 2 0 0116.8 20H7"
      />
    </svg>
  );
}

// Thời gian hiện thông báo cảm ơn/xin lỗi trước khi tự ẩn.
export const FEEDBACK_NOTICE_MS = 5000;

const NOTICES = {
  thanks: 'Cảm ơn bạn đã đánh giá!',
  sorry: 'Xin lỗi vì câu trả lời chưa tốt. Bạn có thể cho biết lý do bên dưới.',
  commentThanks: 'Cảm ơn góp ý của bạn.',
  error: 'Chưa lưu được đánh giá, thử lại sau.',
};

// Nút 👍/👎 cho câu trả lời đã lưu của tài khoản đăng nhập. Đánh giá xong thì ẩn cả hai nút:
// 👍 ẩn ngay và cảm ơn; 👎 xin lỗi, mở ô lý do (không bắt buộc), gửi hoặc bỏ qua thì ẩn.
// Câu trả lời đã đánh giá từ trước không hiện nút nữa. Ghi chú chỉ lưu trong CSDL của dự án.
export default function AnswerFeedback({ requestId, initialRating = null }) {
  const [rating, setRating] = useState(initialRating);
  const [phase, setPhase] = useState(initialRating == null ? 'choosing' : 'done');
  const [notice, setNotice] = useState(null);
  const [comment, setComment] = useState('');
  const [saving, setSaving] = useState(false);
  const commentId = useId();

  useEffect(() => {
    if (!notice) return undefined;
    const timer = window.setTimeout(() => setNotice(null), FEEDBACK_NOTICE_MS);
    return () => window.clearTimeout(timer);
  }, [notice]);

  const send = async (nextRating, nextComment = null) => {
    setSaving(true);
    try {
      await submitAnswerFeedback({ requestId, rating: nextRating, comment: nextComment });
      setRating(nextRating);
      return true;
    } catch {
      // Lỗi thì giữ nút để người dùng thử lại.
      setNotice({ kind: 'error' });
      return false;
    } finally {
      setSaving(false);
    }
  };

  const rateUp = async () => {
    if (await send(1)) {
      setPhase('done');
      setNotice({ kind: 'thanks' });
    }
  };

  const rateDown = async () => {
    if (await send(-1)) {
      setPhase('commenting');
      setNotice({ kind: 'sorry' });
    }
  };

  const finishComment = () => {
    setComment('');
    setPhase('done');
  };

  const submitComment = async (event) => {
    event.preventDefault();
    const text = comment.trim();
    if (!text) {
      finishComment();
      return;
    }
    if (await send(-1, text)) {
      finishComment();
      setNotice({ kind: 'commentThanks' });
    }
  };

  if (phase === 'done' && !notice) return null;

  return (
    <div className="answer-feedback">
      {phase !== 'done' && (
        <div className="answer-feedback-buttons" role="group" aria-label="Đánh giá câu trả lời">
          <button
            type="button"
            className={`answer-copy-btn answer-feedback-btn ${rating === 1 ? 'answer-feedback-btn-active' : ''}`}
            onClick={rateUp}
            disabled={saving}
            aria-pressed={rating === 1}
            aria-label="Câu trả lời hữu ích"
            title="Hữu ích"
          >
            <ThumbIcon />
          </button>
          <button
            type="button"
            className={`answer-copy-btn answer-feedback-btn ${rating === -1 ? 'answer-feedback-btn-active' : ''}`}
            onClick={rateDown}
            disabled={saving}
            aria-pressed={rating === -1}
            aria-label="Câu trả lời chưa tốt"
            title="Chưa tốt"
          >
            <ThumbIcon down />
          </button>
        </div>
      )}

      {notice && (
        <span
          key={notice.kind}
          className={`answer-feedback-note ${notice.kind === 'error' ? 'answer-feedback-error' : ''}`}
          role="status"
        >
          {NOTICES[notice.kind]}
        </span>
      )}

      {phase === 'commenting' && (
        <form className="answer-feedback-form" onSubmit={submitComment}>
          <label htmlFor={commentId} className="answer-feedback-label">
            Câu trả lời chưa tốt ở đâu? (không bắt buộc)
          </label>
          <textarea
            id={commentId}
            className="answer-feedback-input"
            rows={2}
            maxLength={COMMENT_MAX_LENGTH}
            value={comment}
            onChange={(event) => setComment(event.target.value)}
            autoFocus
          />
          <div className="answer-feedback-actions">
            <button type="button" className="answer-copy-btn" onClick={finishComment} disabled={saving}>
              Bỏ qua
            </button>
            <button type="submit" className="answer-copy-btn answer-feedback-send" disabled={saving}>
              Gửi góp ý
            </button>
          </div>
        </form>
      )}
    </div>
  );
}
