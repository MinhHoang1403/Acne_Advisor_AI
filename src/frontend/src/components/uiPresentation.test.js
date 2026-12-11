import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';

function readSource(relativePath) {
  return fs.readFileSync(new URL(relativePath, import.meta.url), 'utf8');
}

test('model picker has no fallback option and always lets the server fall back', () => {
  const chatInput = readSource('./ChatInput.jsx');
  const modelSelector = readSource('./ModelSelector.jsx');

  assert.doesNotMatch(chatInput, /Auto fallback/);
  assert.doesNotMatch(modelSelector, /Auto fallback/);
  assert.doesNotMatch(modelSelector, /type="checkbox"/);
  assert.match(modelSelector, /allowModelFallback: true/);
  assert.match(modelSelector, /localStorage\.removeItem\(LEGACY_FALLBACK_KEY\)/);
  assert.match(chatInput, /onSubmit\(message, modelConfig\)/);
});

test('model picker lists every available model the server returns and hides offline ones', () => {
  const modelSelector = readSource('./ModelSelector.jsx');
  const chatInput = readSource('./ChatInput.jsx');

  // Gemini 3.1 Flash-Lite chọn được lại; model local (Qwen) do server lọc theo quyền admin.
  assert.doesNotMatch(modelSelector, /HIDDEN_MODEL_IDS/);
  assert.match(modelSelector, /catalog\.filter\(\(m\) => m\.available\)/);
  assert.match(modelSelector, /return 'Gemini 3\.1 Flash-Lite';/);
  assert.doesNotMatch(modelSelector, /Offline/);
  // Đăng nhập/đăng xuất đổi key để tải lại danh sách model theo quyền mới.
  assert.match(chatInput, /<ModelSelector\s+key=\{modelCatalogKey\}/);
});

test('model picker is a keyboard-operable listbox', () => {
  const modelSelector = readSource('./ModelSelector.jsx');

  assert.match(modelSelector, /aria-haspopup="listbox"/);
  assert.match(modelSelector, /aria-expanded=\{open\}/);
  assert.match(modelSelector, /role="listbox"/);
  assert.match(modelSelector, /role="option"/);
  assert.match(modelSelector, /aria-selected=\{isSelected\}/);
  for (const key of ['ArrowDown', 'ArrowUp', 'Home', 'End', 'Escape']) {
    assert.match(modelSelector, new RegExp(`'${key}'`));
  }
  assert.match(modelSelector, /triggerRef\.current\?\.focus\(\)/);
});

test('model picker list is a compact popover above the composer', () => {
  const styles = readSource('../styles.css');
  const pickerStyles = styles.slice(styles.indexOf('Chọn model trả lời (composer)'));

  assert.match(pickerStyles, /\.model-picker\s*{[^}]*position: relative;/s);
  assert.match(pickerStyles, /\.model-picker-list\s*{[^}]*position: absolute;[^}]*bottom: calc\(100% \+ 8px\);/s);
  assert.match(pickerStyles, /\.model-picker-list\s*{[^}]*width: min\(256px, calc\(100vw - 32px\)\);/s);
  assert.match(pickerStyles, /prefers-reduced-motion: reduce/);
  assert.match(styles, /\.chat-input-form,\s*\.chat-composer-row\s*{[^}]*overflow: visible;/s);
});

test('model selector still renders catalog models from the backend', () => {
  const modelSelector = readSource('./ModelSelector.jsx');

  assert.match(modelSelector, /fetchModels/);
  assert.match(modelSelector, /data\.default_provider/);
  assert.match(modelSelector, /models\.map/);
  assert.match(modelSelector, /compactModelLabel/);
  assert.match(modelSelector, /fullModelLabel/);
});

test('assistant messages no longer render a leading lightning avatar', () => {
  const chatMessage = readSource('./ChatMessage.jsx');
  const chatWindow = readSource('./ChatWindow.jsx');

  assert.doesNotMatch(chatMessage, /chat-avatar-assistant/);
  assert.doesNotMatch(chatMessage, /M13 10V3L4 14h7v7l9-11h-7z/);
  assert.doesNotMatch(chatWindow, /chat-avatar-assistant/);
  assert.doesNotMatch(chatWindow, /M13 10V3L4 14h7v7l9-11h-7z/);
});

test('source details and markdown table presentation remain accessible', () => {
  const chatMessage = readSource('./ChatMessage.jsx');
  const markdown = readSource('../utils/markdown.js');
  const styles = readSource('../styles.css');

  assert.match(chatMessage, /sourceDisplayLabels/);
  assert.doesNotMatch(chatMessage, /graph_facts|DebugPanel|guardrail/);
  assert.match(chatMessage, /answer-details-toggle/);
  assert.match(chatMessage, /aria-expanded=\{detailsOpen\}/);
  assert.match(chatMessage, /Chi tiết/);
  assert.match(chatMessage, /detailsOpen &&/);
  assert.match(chatMessage, /Tài liệu tham khảo/);
  assert.match(chatMessage, /Mô hình trả lời/);
  assert.match(chatMessage, /Boolean\(nonGeneratedDetails\)/);
  assert.match(chatMessage, /Trạng thái: \{nonGeneratedDetails\.status\}/);
  assert.match(chatMessage, /Lý do: \{nonGeneratedDetails\.reason\}/);
  assert.match(chatMessage, /Model quyết định: \{nonGeneratedDetails\.decisionModel\}/);
  assert.doesNotMatch(chatMessage, /fallback_reason_code|evidence_gap/);
  assert.doesNotMatch(chatMessage, /Nguồn đã truy hồi|responseBadgeLabel|metadata\.retrieval|dense_bm25_rrf/);
  assert.match(chatMessage, /chat-meta-source-list/);
  assert.doesNotMatch(chatMessage, /sourceLabels\.join\(', '\)/);
  assert.match(markdown, /className: 'chat-markdown-table'/);
  assert.match(styles, /\.chat-table-wrapper/);
  assert.match(styles, /\.answer-details-panel/);
});

test('composer focus stays on the container without native textarea rectangle', () => {
  const chatInput = readSource('./ChatInput.jsx');
  const styles = readSource('../styles.css');
  const interactionStyles = styles.slice(styles.indexOf('Composer focus and message hierarchy'));

  assert.match(chatInput, /<textarea/);
  assert.match(chatInput, /className=\{`chat-textarea/);
  assert.match(chatInput, /aria-label="Nhập câu hỏi về tình trạng mụn"/);
  assert.match(chatInput, /aria-label="Gửi câu hỏi"/);
  assert.match(interactionStyles, /\.chat-textarea,[\s\S]*?\.chat-textarea:focus-visible\s*{[^}]*outline: none;[^}]*box-shadow: none;/s);
  assert.match(interactionStyles, /\.chat-input-form:focus-within\s*{[^}]*box-shadow:/s);
});

test('message hierarchy keeps user text light and assistant markdown prominent', () => {
  const chatMessage = readSource('./ChatMessage.jsx');
  const markdown = readSource('../utils/markdown.js');
  const styles = readSource('../styles.css');
  const messageStyles = styles.slice(styles.indexOf('Composer focus and message hierarchy'));

  assert.match(chatMessage, /<div className="chat-user-text">\{msg\.content\}<\/div>/);
  assert.doesNotMatch(chatMessage, /<strong>\{msg\.content\}<\/strong>/);
  assert.match(chatMessage, /formatText\(msg\.content\)/);
  assert.match(markdown, /React\.createElement\(\s*'strong'/);
  assert.match(messageStyles, /\.chat-user-text\s*{[^}]*background: #f7f7f8;/s);
  assert.match(messageStyles, /\.chat-user-text\s*{[^}]*font-weight: 400;/s);
  assert.match(messageStyles, /\.chat-assistant-text\s*{[^}]*color: #0f172a;[^}]*line-height: 1\.74;/s);
});

test('white neutral theme and Acne Advisor AI favicon are active', () => {
  const styles = readSource('../styles.css');
  const indexHtml = readSource('../../index.html');
  const favicon = readSource('../../public/favicon.svg');
  const themeStyles = styles.slice(styles.indexOf('White/neutral theme overrides'));

  assert.match(themeStyles, /--app-bg: #ffffff/);
  assert.match(themeStyles, /\.app-layout,[\s\S]*?background: #ffffff;/);
  assert.match(themeStyles, /\.chat-user-text\s*{[^}]*background: #f3f4f6;/s);
  assert.match(indexHtml, /href="\/favicon\.svg"/);
  assert.match(favicon, /Acne Advisor AI/);
  assert.match(favicon, /<rect[^>]+fill="#111827"/);
  assert.doesNotMatch(favicon, /863bff|7e14ff|lightning|bolt/);
});

test('empty state renders four suggestion cards', () => {
  const emptyState = readSource('./EmptyState.jsx');
  const chatWindow = readSource('./ChatWindow.jsx');
  const styles = readSource('../styles.css');
  const emptyStateStyles = styles.slice(styles.indexOf('Empty state, brand, fallback popover, and title'));

  assert.match(emptyState, /Tôi có thể tư vấn gì liên quan đến mụn cho bạn\?/);
  assert.match(emptyState, /Hỏi về triệu chứng, hoạt chất, routine hoặc dấu hiệu cần đi khám\./);
  assert.match(emptyState, /Tư vấn theo triệu chứng/);
  assert.match(emptyState, /Tra cứu hoạt chất trị mụn/);
  assert.match(emptyState, /Khi nào cần đi khám/);
  assert.match(emptyState, /So sánh thuốc\/routine/);
  assert.match(emptyState, /onSendQuestion\(q\.prompt\)/);
  assert.match(chatWindow, /chat-scroll-area-empty/);
  // Căn giữa an toàn: margin auto về 0 khi nội dung cao hơn vùng cuộn, tiêu đề không bị cắt.
  assert.match(emptyStateStyles, /\.chat-scroll-area-empty\s*{[^}]*flex-direction: column;/s);
  assert.match(emptyStateStyles, /\.chat-scroll-area-empty \.empty-state\s*{[^}]*margin-block: auto;/s);
  assert.match(emptyStateStyles, /\.chat-scroll-area-empty \.empty-state\s*{[^}]*transform: none;/s);
});

test('sidebar chat history and accessibility labels are preserved', () => {
  const sidebar = readSource('./Sidebar.jsx');
  const chatWindow = readSource('./ChatWindow.jsx');
  const chatInput = readSource('./ChatInput.jsx');

  assert.match(sidebar, /visibleSessions\.map/);
  assert.match(sidebar, /onSelectSession\(session\.id\)/);
  assert.match(sidebar, /aria-current=\{activeSessionId === session\.id \? 'page' : undefined\}/);
  assert.match(sidebar, /aria-label="Lịch sử chat"/);
  assert.match(sidebar, /aria-label="Ẩn thanh lịch sử chat"/);
  assert.match(chatWindow, /aria-label="Mở thanh lịch sử chat"/);
  assert.match(chatInput, /aria-label="Nhập câu hỏi về tình trạng mụn"/);
  assert.match(chatInput, /aria-label="Gửi câu hỏi"/);
});

test('chat history titles are generated from the first user message only', () => {
  const app = readSource('../App.jsx');

  assert.match(app, /deriveChatTitleFromFirstUserMessage/);
  assert.match(app, /shouldGenerateSessionTitle/);
  assert.doesNotMatch(app, /substring\(0, 40\)/);
  assert.match(app, /apiRenameSession\(responseSessionId, generatedSessionTitle\)/);
  assert.match(app, /messages: \[\.\.\.s\.messages, userMsgObj\]/);
  assert.doesNotMatch(app, /assistantMsgObj[\s\S]*title:/);
});

test('main top header is removed and stable status lives in the top-right badge', () => {
  const chatWindow = readSource('./ChatWindow.jsx');
  const sidebar = readSource('./Sidebar.jsx');
  const app = readSource('../App.jsx');
  const statusBadge = readSource('./ConnectionStatus.jsx');
  const connectionState = readSource('../utils/connectionState.js');
  const styles = readSource('../styles.css');
  const layoutStyles = styles.slice(styles.indexOf('Empty state, brand, fallback popover, and title'));

  assert.doesNotMatch(chatWindow, /<header className="chat-header">/);
  assert.doesNotMatch(sidebar, /Backend sẵn sàng/);
  assert.doesNotMatch(sidebar, /Hệ thống đang hoạt động ổn định/);
  assert.doesNotMatch(app, /Đang kiểm tra kết nối backend/);
  assert.doesNotMatch(sidebar, /Đang kiểm tra kết nối backend/);
  assert.match(connectionState, /connectionState === 'connected'\) return 'Đang hoạt động'/);
  assert.match(connectionState, /return 'Đang chờ kết nối'/);
  assert.match(statusBadge, /compactConnectionLabel/);
  assert.match(app, /<ConnectionStatus connectionState=/);
  assert.doesNotMatch(sidebar, /sidebar-footer/);
  assert.match(styles, /\.connection-status\s*{[^}]*position: fixed;[^}]*right: 16px;/s);
  assert.match(sidebar, /Acne Advisor AI/);
  assert.doesNotMatch(sidebar, /sidebar-brand-mark/);
  assert.doesNotMatch(sidebar, /Thông tin tham khảo/);
  assert.match(styles, /\.chat-header\s*{[^}]*display: none;/s);
  assert.match(layoutStyles, /\.sidebar-inline-toggle-btn/);
  assert.match(layoutStyles, /\.sidebar-title\s*{[^}]*font-size: 20px;[^}]*font-weight: 650;/s);
  assert.match(styles, /\.sidebar-reopen-btn/);
  assert.match(styles, /\.sidebar-brand-mark,[\s\S]*?display: none;/);
  // Ô báo trong sidebar chỉ dành cho lúc mất kết nối; "kết nối hạn chế" chỉ hiện ở nút trạng thái.
  assert.match(sidebar, /showConnectionBanner = connectionState === 'disconnected'/);
  assert.doesNotMatch(styles, /sidebar-offline-banner-(checking|recovering|degraded)/);
});

test('narrow composer keeps a compact row layout and the guest quota sits under the composer', () => {
  const styles = readSource('../styles.css');
  const sidebar = readSource('./Sidebar.jsx');
  const chatInput = readSource('./ChatInput.jsx');
  const chatWindow = readSource('./ChatWindow.jsx');

  assert.doesNotMatch(styles, /\.chat-input-actions\s*{[^}]*flex-direction: column;/s);
  assert.match(styles, /\.chat-composer-row\s*{[^}]*flex-direction: row;[^}]*flex-wrap: wrap;/s);
  // Số lượt khách là ghi chú gọn dưới ô nhập, không còn nằm trong sidebar.
  assert.doesNotMatch(sidebar, /sidebar-guest-quota|Chế độ khách/);
  assert.match(chatWindow, /`Còn \$\{guestQuota\.questions_remaining\}\/\$\{guestQuota\.question_limit\} lượt`/);
  assert.ok(chatInput.indexOf('</form>') < chatInput.indexOf('chat-input-footnote'));
  // Nút đăng nhập cùng lề ngang 14px và chiều cao 42px với nút "Đoạn chat mới".
  assert.match(styles, /\.sidebar-guest\s*{\s*padding: 12px 14px 14px;/);
  assert.match(styles, /\.sidebar-login-btn\s*{[^}]*min-height: 42px;/s);
});

test('chat column shrinks with the sidebar and ordered lists keep their numbers', () => {
  const styles = readSource('../styles.css');
  const chatInput = readSource('./ChatInput.jsx');

  // min-width: auto mặc định của flex làm cột chat tràn ra ngoài khi có bảng rộng.
  assert.match(styles, /\.chat-window,\s*\.chat-scroll-area,\s*\.chat-input-wrapper\s*{\s*min-width: 0;/);
  assert.match(styles, /@container \(max-width: 600px\)/);
  assert.match(styles, /\.chat-list-ordered > \.chat-list-item\s*{\s*list-style-type: decimal;/);
  assert.match(chatInput, /!isInvalid && !isLoading && !disabled \? 'chat-send-btn-active'/);
});

test('error notice is dismissible, status badge collapses to a dot and the composer gap stays tight', () => {
  const styles = readSource('../styles.css');
  const chatWindow = readSource('./ChatWindow.jsx');
  const errorNotice = readSource('./ErrorNotice.jsx');
  const app = readSource('../App.jsx');

  // Cả hai chỗ hiển thị lỗi dùng chung một thành phần có nút đóng.
  assert.equal(chatWindow.match(/<ErrorNotice message=\{error\} onDismiss=\{onDismissError\} \/>/g)?.length, 2);
  assert.match(errorNotice, /role="alert"/);
  assert.match(errorNotice, /aria-label="Đóng thông báo lỗi"/);
  assert.match(app, /onDismissError=\{\(\) => setError\(null\)\}/);

  assert.match(styles, /\.connection-status-connected\s*{[^}]*width: 24px;[^}]*height: 24px;/s);
  assert.match(styles, /\.connection-status-connected \.connection-status-label\s*{[^}]*clip-path: inset\(50%\);/s);

  const tail = styles.slice(styles.lastIndexOf('Khoảng cách tin nhắn cuối'));
  assert.match(tail, /\.chat-messages-list\s*{\s*padding-bottom: 8px;/);
  assert.match(tail, /\.chat-input-wrapper\s*{\s*padding-top: 8px;/);
});

test('account row has a settings menu and each chat can be deleted after confirmation', () => {
  const sidebar = readSource('./Sidebar.jsx');
  const app = readSource('../App.jsx');

  assert.match(sidebar, /aria-label="Cài đặt tài khoản"/);
  assert.match(sidebar, /aria-haspopup="menu"/);
  assert.match(sidebar, /Thông tin cá nhân/);
  assert.match(sidebar, /Đăng xuất/);
  assert.match(sidebar, /Xoá đoạn chat/);
  assert.match(app, /onDeleteSession=\{requestDeleteSession\}/);
});

test('destructive actions use the styled confirm dialog and menus stay inside the viewport', () => {
  const sidebar = readSource('./Sidebar.jsx');
  const app = readSource('../App.jsx');
  const confirmDialog = readSource('./ConfirmDialog.jsx');
  const styles = readSource('../styles.css');

  // Không còn hộp confirm mặc định của trình duyệt; focus mặc định ở nút Huỷ.
  assert.doesNotMatch(sidebar + app, /window\.confirm/);
  assert.match(confirmDialog, /role="alertdialog"/);
  assert.match(confirmDialog, /cancelRef\.current\?\.focus\(\)/);
  assert.match(app, /onDeleteAllSessions=\{requestDeleteAllSessions\}/);

  // Menu đoạn chat sát mép dưới mở lên trên; nút 3 chấm luôn hiện trên màn hình cảm ứng.
  assert.match(sidebar, /setMenuOpensUp\(spaceBelow < SESSION_MENU_HEIGHT && spaceAbove > spaceBelow\)/);
  assert.match(styles, /\.session-dropdown-up\s*{[^}]*bottom: 100%;/s);
  assert.match(styles, /@media \(hover: none\)\s*{\s*\.session-menu-btn\s*{\s*opacity: 1;/);

  // Màn hình hẹp: khung theo dvh và sidebar (lớp phủ) mặc định đóng.
  assert.match(styles, /\.app-layout\s*{\s*height: 100dvh;/);
  assert.match(app, /useState\(\(\) => !isOverlaySidebarViewport\(\)\)/);
});

test('answer feedback is only rendered for signed-in users and never sends identity', () => {
  const chatWindow = readSource('./ChatWindow.jsx');
  const chatMessage = readSource('./ChatMessage.jsx');
  const feedback = readSource('./AnswerFeedback.jsx');
  const app = readSource('../App.jsx');

  assert.match(app, /canRateAnswers=\{Boolean\(userId\) && backendOnline\}/);
  assert.match(chatWindow, /canRate=\{canRateAnswers\}/);
  assert.match(chatMessage, /canRate && !isUser && !msg\.pendingRequest/);
  assert.match(feedback, /maxLength=\{COMMENT_MAX_LENGTH\}/);
  assert.match(feedback, /aria-pressed=\{rating === -1\}/);
});

test('answer feedback hides both buttons once rated and shows a 5-second notice', () => {
  const feedback = readSource('./AnswerFeedback.jsx');

  assert.match(feedback, /export const FEEDBACK_NOTICE_MS = 5000;/);
  assert.match(feedback, /setTimeout\(\(\) => setNotice\(null\), FEEDBACK_NOTICE_MS\)/);
  // Đã đánh giá từ trước thì không hiện nút; 👍 xong ẩn ngay; 👎 mở ô lý do rồi ẩn khi gửi/bỏ qua.
  assert.match(feedback, /useState\(initialRating == null \? 'choosing' : 'done'\)/);
  assert.match(feedback, /if \(await send\(1\)\) {\s*setPhase\('done'\);\s*setNotice\({ kind: 'thanks' }\);/);
  assert.match(feedback, /if \(await send\(-1\)\) {\s*setPhase\('commenting'\);\s*setNotice\({ kind: 'sorry' }\);/);
  assert.match(feedback, /onClick=\{finishComment\}/);
  assert.match(feedback, /\{phase !== 'done' && \(/);
});
