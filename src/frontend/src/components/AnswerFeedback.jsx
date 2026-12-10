import { useId, useState } from 'react';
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

// Nút 👍/👎 cho câu trả lời đã lưu của tài khoản đăng nhập. Bấm 👎 mở ô ghi chú không bắt
// buộc; ghi chú chỉ lưu trong cơ sở dữ liệu của dự án.
export default function AnswerFeedback({ requestId, initialRating = null }) {
  const [rating, setRating] = useState(initialRating);
  const [commentOpen, setCommentOpen] = useState(false);
  const [comment, setComment] = useState('');
  const [status, setStatus] = useState('idle');
  const commentId = useId();

  const send = async (nextRating, nextComment = null) => {
    setStatus('saving');
    try {
      await submitAnswerFeedback({ requestId, rating: nextRating, comment: nextComment });
      setRating(nextRating);
      setStatus(nextComment ? 'thanked' : 'idle');
      return true;
    } catch {
      setStatus('error');
      return false;
    }
  };

  const rateUp = async () => {
    setCommentOpen(false);
    await send(1);
  };

  const rateDown = async () => {
    if (await send(-1)) setCommentOpen(true);
  };

  const submitComment = async (event) => {
    event.preventDefault();
    const text = comment.trim();
    if (!text) {
      setCommentOpen(false);
      return;
    }
    if (await send(-1, text)) {
      setComment('');
      setCommentOpen(false);
    }
  };

  const saving = status === 'saving';

  return (
    <div className="answer-feedback">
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
        {status === 'error' && (
          <span className="answer-feedback-note answer-feedback-error" role="status">
            Chưa lưu được đánh giá, thử lại sau.
          </span>
        )}
        {status === 'thanked' && (
          <span className="answer-feedback-note" role="status">Cảm ơn góp ý của bạn.</span>
        )}
      </div>

      {commentOpen && (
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
          />
          <div className="answer-feedback-actions">
            <button type="button" className="answer-copy-btn" onClick={() => setCommentOpen(false)}>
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
