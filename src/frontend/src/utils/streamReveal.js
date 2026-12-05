// Nhả dần chữ đang stream ra màn hình. Mô hình trả về từng cục ~80–110 ký tự cách nhau
// 50–300 ms; đổ nguyên cục làm chữ nhảy theo dòng. Mỗi khung hình hiện thêm một phần của
// lượng chữ còn chờ, nên tốc độ tự tăng khi dồn nhiều và chữ không trễ quá vài khung hình.

// Số khung hình (~60 fps) để bắt kịp lượng chữ đang chờ: 6 khung ≈ 100 ms.
export const CATCH_UP_FRAMES = 6;
// Tối thiểu mỗi khung hình để đoạn chờ ngắn không bị nhỏ giọt từng ký tự.
export const MIN_CHARS_PER_FRAME = 2;

/** Độ dài phần chữ nên hiển thị ở khung hình tiếp theo. */
export function nextRevealLength(shownLength, target) {
  const backlog = target.length - shownLength;
  if (backlog <= 0) return target.length;
  const step = Math.max(MIN_CHARS_PER_FRAME, Math.ceil(backlog / CATCH_UP_FRAMES));
  let next = Math.min(target.length, shownLength + step);
  // Không cắt đôi cặp surrogate (emoji, ký tự ngoài BMP).
  const code = target.charCodeAt(next - 1);
  if (next < target.length && code >= 0xd800 && code <= 0xdbff) next += 1;
  return next;
}
