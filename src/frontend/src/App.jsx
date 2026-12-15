import { useState, useEffect, useCallback, useRef } from 'react';
import Sidebar from './components/Sidebar.jsx';
import ChatWindow from './components/ChatWindow.jsx';
import ProfileDialog from './components/ProfileDialog.jsx';
import AdminConsole from './components/AdminConsole.jsx';
import ConfirmDialog from './components/ConfirmDialog.jsx';
import AuthDialog from './components/AuthDialog.jsx';
import { nextRevealLength } from './utils/streamReveal.js';
import ConnectionStatus from './components/ConnectionStatus.jsx';
import { resolveConnectionState } from './utils/connectionState.js';
import { securityNoticeText } from './utils/authFields.js';
import {
  CONNECTION_STATES,
  HEALTH_TIMING,
  classifyHealthResult,
  isBackendReachable,
  nextHealthDelayMs,
  shouldTreatChatErrorAsDisconnected,
} from './api/connectivity.js';
import {
  sendChatMessage,
  streamChatMessage,
  checkBackendHealth,
  fetchSessions,
  fetchMessages,
  renameSession as apiRenameSession,
  hideSession as apiHideSession,
  deleteSession as apiDeleteSession,
  deleteAllChatSessions,
} from './api/chatApi.js';
import {
  fetchCurrentUser,
  googleLoginUrl,
  loginErrorMessage,
  logout as apiLogout,
  updateProfile,
} from './api/authApi.js';
import {
  loadSessions,
  saveSessions,
  loadActiveSessionId,
  saveActiveSessionId,
  loadHistoryHiddenAt,
  saveHistoryHiddenAt,
  generateId,
  clearLocalChatCache,
  clearLegacyUnscopedCache,
  savePendingGuestClaim,
  takePendingGuestClaim,
} from './utils/storage.js';
import {
  deriveChatTitleFromFirstUserMessage,
  shouldGenerateSessionTitle,
} from './utils/chatTitle.js';
import { mergeSessionMessages, mergeSessionSummaries } from './utils/sessionMerge.js';
import { prepareChatTurn } from './utils/chatRequest.js';

// Đọc và xóa tham số kết quả đăng nhập trên URL (backend redirect về `/?login_error=...`).
function consumeLoginRedirectError() {
  const url = new URL(window.location.href);
  const code = url.searchParams.get('login_error');
  if (!code) return null;
  url.searchParams.delete('login_error');
  window.history.replaceState(null, '', `${url.pathname}${url.search}${url.hash}`);
  return loginErrorMessage(code);
}

// App sở hữu session state, request lifecycle và đồng bộ localStorage/backend.
// Component con chỉ nhận dữ liệu/handler để render; HTTP contract thuộc chatApi/authApi.
// Khách: chat chỉ nằm trong bộ nhớ (reload là mất), giới hạn câu hỏi do server kiểm soát.
// Đã đăng nhập: lịch sử lấy từ PostgreSQL theo tài khoản, cache cục bộ tách theo user.
const STREAM_REVEAL_DRAIN_MAX_MS = 500;

function waitForStreamReveal(shownLengthRef, bufferRef) {
  return new Promise((resolve) => {
    const startedAt = performance.now();
    const check = () => {
      const drained = shownLengthRef.current >= bufferRef.current.length;
      if (drained || performance.now() - startedAt > STREAM_REVEAL_DRAIN_MAX_MS) resolve();
      else requestAnimationFrame(check);
    };
    check();
  });
}

// Người dùng tắt hiệu ứng chuyển động thì hiện ngay toàn bộ chữ đã nhận.
function prefersReducedMotion() {
  return typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

// Khớp breakpoint `@media (max-width: 768px)` trong styles.css, nơi sidebar thành lớp phủ.
function isOverlaySidebarViewport() {
  return typeof window !== 'undefined' && window.matchMedia('(max-width: 768px)').matches;
}

export default function App() {
  // State dùng chung của shell chat.
  const [auth, setAuth] = useState({
    status: 'loading',
    user: null,
    guest: null,
    loginAvailable: false,
    googleAvailable: false,
    localAvailable: false,
    signupAvailable: false,
  });
  // Hộp thoại tài khoản đang mở: { mode: 'login' | 'register', claimSession } hoặc null.
  const [authDialog, setAuthDialog] = useState(null);
  // Cảnh báo một lần khi mật khẩu vừa được đặt lại bằng mã (server chỉ gửi một lần).
  const [securityNotice, setSecurityNotice] = useState(null);
  const [profileOpen, setProfileOpen] = useState(false);
  const [adminOpen, setAdminOpen] = useState(false);
  // Hộp xác nhận cho thao tác xoá: { title, message, confirmLabel, onConfirm }.
  const [confirmRequest, setConfirmRequest] = useState(null);
  const [sessions, setSessions] = useState([]);
  const [activeSessionId, setActiveSessionId] = useState(null);
  const [message, setMessage] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  // Trên màn hình hẹp sidebar là lớp phủ che khung chat, nên mặc định đóng.
  const [sidebarOpen, setSidebarOpen] = useState(() => !isOverlaySidebarViewport());
  const [connectionStatus, setConnectionStatus] = useState({
    state: CONNECTION_STATES.CHECKING,
    message: 'Đang chờ kết nối',
    health: null,
    reason: null,
  });
  const [loadingMessages, setLoadingMessages] = useState(false);
  const [streamingSessionId, setStreamingSessionId] = useState(null);
  const [streamingStage, setStreamingStage] = useState('');
  const [streamingDraft, setStreamingDraft] = useState('');
  const [modelConfig, setModelConfig] = useState(null);
  const [historyHiddenAt, setHistoryHiddenAt] = useState(null);
  const requestInFlight = useRef(false);
  const selectionSequence = useRef(0);
  const messageLoadSequence = useRef(0);
  const chatAbortRef = useRef(null);
  // Chữ stream đã nhận (buffer) và độ dài đang hiển thị; vòng rAF nhả dần phần chênh lệch.
  const streamDraftBufferRef = useRef('');
  const streamShownLengthRef = useRef(0);
  const streamRafRef = useRef(null);

  useEffect(() => () => {
    chatAbortRef.current?.abort();
    if (streamRafRef.current) cancelAnimationFrame(streamRafRef.current);
  }, []);

  const backendSessionsLoaded = useRef(false);
  const healthTimerRef = useRef(null);
  const healthAbortRef = useRef(null);
  const healthSequenceRef = useRef(0);
  const healthAttemptRef = useRef(0);

  // Derived state không được persist riêng để tránh hai nguồn sự thật.
  const activeSession = sessions.find((s) => s.id === activeSessionId) || null;
  const chatHistory = activeSession ? activeSession.messages : [];
  const backendOnline = isBackendReachable(connectionStatus);
  const userId = auth.user?.id || null;
  const isGuest = auth.status === 'ready' && !auth.user;
  const guestLimitReached = Boolean(isGuest && auth.guest && auth.guest.questions_remaining <= 0);
  const loadedScopeRef = useRef(null);
  const pendingClaimRef = useRef(null);

  // Khi danh tính đổi (đăng nhập/đăng xuất), nạp đúng cache của tài khoản đó; khách
  // bắt đầu trống và không đọc cache của ai.
  const switchIdentityScope = useCallback((nextUserId) => {
    const scope = nextUserId || 'guest';
    if (loadedScopeRef.current === scope) return;
    const previousScope = loadedScopeRef.current;
    loadedScopeRef.current = scope;
    backendSessionsLoaded.current = false;
    selectionSequence.current++;
    if (nextUserId) {
      const claimed = pendingClaimRef.current;
      pendingClaimRef.current = null;
      setSessions(loadSessions(nextUserId));
      setActiveSessionId(claimed || loadActiveSessionId(nextUserId));
      setHistoryHiddenAt(loadHistoryHiddenAt(nextUserId));
    } else if (previousScope) {
      // Vừa đăng xuất: không giữ lại đoạn chat của tài khoản trên màn hình.
      setSessions([]);
      setActiveSessionId(null);
      setHistoryHiddenAt(null);
    }
  }, []);

  const refreshAuth = useCallback(async () => {
    try {
      const me = await fetchCurrentUser();
      const nextUser = me.authenticated ? me.user : null;
      switchIdentityScope(nextUser?.id || null);
      setAuth({
        status: 'ready',
        user: nextUser,
        guest: me.authenticated ? null : me.guest,
        loginAvailable: Boolean(me.login_available),
        googleAvailable: Boolean(me.google_available),
        localAvailable: Boolean(me.local_available),
        signupAvailable: Boolean(me.signup_available),
      });
      const noticeText = securityNoticeText(nextUser?.security_notice);
      if (noticeText) setSecurityNotice(noticeText);
      return me;
    } catch (err) {
      setAuth((prev) => (prev.status === 'ready' ? prev : { ...prev, status: 'unavailable' }));
      console.warn('Failed to load current user:', err);
      return null;
    }
  }, [switchIdentityScope]);

  // Khởi động: dọn cache cũ không gắn tài khoản, đọc lỗi đăng nhập trên URL, lấy danh tính.
  useEffect(() => {
    clearLegacyUnscopedCache();
    // Gọi ngoài thân effect (macrotask) để setState chỉ xảy ra sau khi có phản hồi; đọc
    // tham số một-lần trong timer để StrictMode (chạy effect hai lần) không làm mất chúng.
    const timer = setTimeout(async () => {
      pendingClaimRef.current = takePendingGuestClaim();
      const loginError = consumeLoginRedirectError();
      await refreshAuth();
      if (loginError) setError(loginError);
    }, 0);
    return () => clearTimeout(timer);
  }, [refreshAuth]);

  // Backend vừa kết nối lại mà chưa lấy được danh tính thì thử lại.
  useEffect(() => {
    if (!backendOnline || auth.status !== 'unavailable') return;
    const timer = setTimeout(refreshAuth, 0);
    return () => clearTimeout(timer);
  }, [backendOnline, auth.status, refreshAuth]);

  // localStorage chỉ giữ cache cho tài khoản đã đăng nhập; khách không lưu gì.
  useEffect(() => {
    if (userId && loadedScopeRef.current === userId) saveSessions(userId, sessions);
  }, [sessions, userId]);

  useEffect(() => {
    if (userId && loadedScopeRef.current === userId) saveActiveSessionId(userId, activeSessionId);
  }, [activeSessionId, userId]);

  useEffect(() => {
    if (userId && loadedScopeRef.current === userId) saveHistoryHiddenAt(userId, historyHiddenAt);
  }, [historyHiddenAt, userId]);

  // Health loop dùng một timer và hủy request cũ để response đến muộn không
  // ghi đè trạng thái của lần check mới hơn.
  useEffect(() => {
    let cancelled = false;

    const clearHealthTimer = () => {
      if (healthTimerRef.current) {
        clearTimeout(healthTimerRef.current);
        healthTimerRef.current = null;
      }
    };

    const scheduleNextCheck = (state) => {
      if (cancelled) return;
      clearHealthTimer();
      const delay = nextHealthDelayMs(state, healthAttemptRef.current, document.visibilityState);
      healthTimerRef.current = setTimeout(() => runHealthCheck('scheduled'), delay);
    };

    const runHealthCheck = async (reason) => {
      const sequence = ++healthSequenceRef.current;
      healthAbortRef.current?.abort();
      const controller = new AbortController();
      healthAbortRef.current = controller;

      setConnectionStatus((prev) => {
        if (prev.state === CONNECTION_STATES.CONNECTED || prev.state === CONNECTION_STATES.DEGRADED) {
          return prev;
        }
        return {
          ...prev,
          state: reason === 'startup' ? CONNECTION_STATES.CHECKING : CONNECTION_STATES.RECOVERING,
          message: 'Đang chờ kết nối',
        };
      });

      const result = await checkBackendHealth({
        timeoutMs: HEALTH_TIMING.timeoutMs,
        signal: controller.signal,
      });

      if (cancelled || sequence !== healthSequenceRef.current) return;

      const nextStatus = classifyHealthResult(result);
      setConnectionStatus(nextStatus);

      if (isBackendReachable(nextStatus)) {
        healthAttemptRef.current = 0;
      } else {
        healthAttemptRef.current += 1;
      }

      scheduleNextCheck(nextStatus.state);
    };

    const handleVisibilityChange = () => {
      if (document.visibilityState === 'visible') {
        runHealthCheck('visible');
      }
    };

    document.addEventListener('visibilitychange', handleVisibilityChange);
    runHealthCheck('startup');

    return () => {
      cancelled = true;
      clearHealthTimer();
      healthAbortRef.current?.abort();
      document.removeEventListener('visibilitychange', handleVisibilityChange);
    };
  }, []);

  // Message bodies được load lười khi người dùng chọn session hoặc khi mở lại tab.
  const _loadMessagesFromBackend = useCallback(async (sessionId) => {
    if (!backendOnline || !sessionId || !userId) return;

    const loadSeq = ++messageLoadSequence.current;
    setLoadingMessages(true);
    try {
      const msgs = await fetchMessages(sessionId);
      if (msgs && msgs.length > 0) {
        const formattedMsgs = msgs.map((m) => ({
          role: m.role,
          content: m.content,
          id: m.id,
          data: m.role === 'assistant' ? {
            answer: m.content,
            sources: m.sources || [],
            metadata: m.metadata || {},
            source_metadata: m.metadata?.source_metadata || [],
            my_rating: m.my_rating ?? null,
          } : undefined,
        }));

        setSessions((prev) =>
          prev.map((s) => {
            if (s.id === sessionId) {
              return {
                ...s,
                messages: mergeSessionMessages(formattedMsgs, s.messages || []),
                _fromBackend: true,
              };
            }
            return s;
          })
        );
      }
    } catch (err) {
      console.warn('Failed to load messages from backend:', err);
    } finally {
      // Chỉ tắt spinner nếu đây vẫn là request tải message mới nhất.
      if (loadSeq === messageLoadSequence.current) {
        setLoadingMessages(false);
      }
    }
  }, [backendOnline, userId]);

  // Chỉ load danh sách PostgreSQL một lần sau khi backend reachable.
  useEffect(() => {
    if (!backendOnline || !userId || loadedScopeRef.current !== userId || backendSessionsLoaded.current) return;
    backendSessionsLoaded.current = true;
    const selectionAtBoot = selectionSequence.current;

    (async () => {
      try {
        const backendSessions = await fetchSessions();
        const normalizedBackendSessions = backendSessions.map((s) => ({
          id: s.id,
          title: s.title,
          createdAt: new Date(s.created_at).getTime(),
          updatedAt: new Date(s.updated_at).getTime(),
          hidden: s.hidden,
          messages: [],
          _fromBackend: true,
        }));

        setSessions((prev) => mergeSessionSummaries(prev, normalizedBackendSessions));

        // Không tự động ghi đè phiên chat nếu người dùng đã chủ động bấm "Cuộc trò chuyện mới" hoặc chọn phiên khác.
        if (selectionAtBoot !== selectionSequence.current) return;

        const backendIds = new Set(normalizedBackendSessions.map((s) => s.id));
        const nextActiveId = activeSessionId || normalizedBackendSessions[0]?.id || null;
        if (!activeSessionId && nextActiveId) {
          setActiveSessionId(nextActiveId);
        }
        if (nextActiveId && backendIds.has(nextActiveId)) {
          _loadMessagesFromBackend(nextActiveId);
        }
      } catch (err) {
        backendSessionsLoaded.current = false;
        console.warn('Failed to load sessions from backend:', err);
      }
    })();
  }, [activeSessionId, backendOnline, userId, _loadMessagesFromBackend]);

  // Event handlers cập nhật local state trước, rồi đồng bộ backend nếu có thể.
  const handleNewChat = useCallback(() => {
    selectionSequence.current++;
    setActiveSessionId(null);
    setError(null);
    setMessage('');
    if (isOverlaySidebarViewport()) setSidebarOpen(false);
  }, []);

  const handleSelectSession = useCallback(
    (id) => {
      selectionSequence.current++;
      setActiveSessionId(id);
      setError(null);
      if (isOverlaySidebarViewport()) {
        setSidebarOpen(false);
      }

      // Session từ backend chỉ mang summary nên cần tải message khi được chọn.
      const session = sessions.find((s) => s.id === id);
      if (session && session._fromBackend && (!session.messages || session.messages.length === 0)) {
        _loadMessagesFromBackend(id);
      } else if (backendOnline && session) {
        // Refresh session local để nhận bản PostgreSQL mới nhất.
        _loadMessagesFromBackend(id);
      }
    },
    [sessions, backendOnline, _loadMessagesFromBackend]
  );

  const handleRenameSession = useCallback(async (id, newTitle) => {
    // Optimistic local update giữ UI phản hồi ngay cả khi backend gián đoạn.
    setSessions((prev) =>
      prev.map((s) => (s.id === id ? { ...s, title: newTitle, updatedAt: Date.now() } : s))
    );

    // Backend sync là best-effort; local title vẫn được giữ nếu request lỗi. Khách chỉ đổi cục bộ.
    if (backendOnline && userId) {
      try {
        await apiRenameSession(id, newTitle);
      } catch (err) {
        console.warn('Failed to rename session on backend:', err);
      }
    }
  }, [backendOnline, userId]);

  const handleHideSession = useCallback(
    async (id) => {
      // Hide chỉ đặt flag local, không xóa session/message.
      setSessions((prev) =>
        prev.map((s) => (s.id === id ? { ...s, hidden: true, updatedAt: Date.now() } : s))
      );

      // Chuyển sang session visible gần nhất nếu session đang mở bị ẩn.
      if (activeSessionId === id) {
        selectionSequence.current++;
        setError(null);
        const remaining = sessions
          .filter((s) => s.id !== id && !s.hidden)
          .sort((a, b) => b.updatedAt - a.updatedAt);
        const nextId = remaining.length > 0 ? remaining[0].id : null;
        setActiveSessionId(nextId);
        if (nextId && backendOnline) {
          _loadMessagesFromBackend(nextId);
        }
      }

      // Đồng bộ flag với PostgreSQL khi backend reachable và đã đăng nhập.
      if (backendOnline && userId) {
        try {
          await apiHideSession(id);
        } catch (err) {
          console.warn('Failed to hide session on backend:', err);
        }
      }
    },
    [activeSessionId, sessions, backendOnline, userId, _loadMessagesFromBackend]
  );

  const handleDeleteSession = useCallback(
    async (id) => {
      // Tài khoản: xoá ở PostgreSQL trước, thất bại thì giữ nguyên để người dùng thử lại.
      // Khách: đoạn chat chỉ nằm trên máy này nên xoá cục bộ là đủ.
      if (userId) {
        try {
          await apiDeleteSession(id);
        } catch (err) {
          if (err?.status !== 404) {
            setError(err?.message || 'Không xoá được đoạn chat. Vui lòng thử lại.');
            return;
          }
        }
      }
      setSessions((prev) => prev.filter((s) => s.id !== id));
      if (activeSessionId === id) {
        selectionSequence.current++;
        setError(null);
        const remaining = sessions
          .filter((s) => s.id !== id && !s.hidden)
          .sort((a, b) => b.updatedAt - a.updatedAt);
        const nextId = remaining.length > 0 ? remaining[0].id : null;
        setActiveSessionId(nextId);
        if (nextId && backendOnline) {
          _loadMessagesFromBackend(nextId);
        }
      }
    },
    [activeSessionId, sessions, backendOnline, userId, _loadMessagesFromBackend]
  );

  const closeConfirm = useCallback(() => setConfirmRequest(null), []);

  const requestDeleteSession = useCallback(
    (id) => {
      const title = sessions.find((s) => s.id === id)?.title || 'Đoạn chat mới';
      setConfirmRequest({
        title: 'Xoá đoạn chat?',
        message: `"${title}" và toàn bộ tin nhắn sẽ bị xoá vĩnh viễn, không thể khôi phục.`,
        confirmLabel: 'Xoá đoạn chat',
        onConfirm: () => handleDeleteSession(id),
      });
    },
    [sessions, handleDeleteSession]
  );

  const handleClearLocalHistory = useCallback(() => {
    selectionSequence.current++;
    chatAbortRef.current?.abort();
    clearLocalChatCache(userId);
    setSessions([]);
    setActiveSessionId(null);
    setHistoryHiddenAt(null);
  }, [userId]);

  const handleHideAllSessions = useCallback(() => {
    selectionSequence.current++;
    setHistoryHiddenAt(Date.now());
    setActiveSessionId(null);
    setError(null);
  }, []);

  const handleShowHistory = useCallback(() => {
    setHistoryHiddenAt(null);
  }, []);

  const handleDeleteAllSessions = useCallback(async () => {
    selectionSequence.current++;
    chatAbortRef.current?.abort();
    if (!userId) {
      setSessions([]);
      setActiveSessionId(null);
      setError(null);
      return;
    }
    try {
      await deleteAllChatSessions();
      clearLocalChatCache(userId);
      setSessions([]);
      setActiveSessionId(null);
      setHistoryHiddenAt(null);
      setError(null);

      if (backendOnline) {
        const backendSessions = await fetchSessions();
        const normalizedBackendSessions = backendSessions.map((s) => ({
          id: s.id,
          title: s.title,
          createdAt: new Date(s.created_at).getTime(),
          updatedAt: new Date(s.updated_at).getTime(),
          hidden: s.hidden,
          messages: [],
          _fromBackend: true,
        }));
        setSessions(normalizedBackendSessions);
      }
    } catch (err) {
      console.error('Failed to delete all chat history:', err);
      const detail = err instanceof Error && err.message ? ` (${err.message})` : '';
      setError(`Không xoá được lịch sử chat${detail}. Hãy kiểm tra backend rồi thử lại.`);
    }
  }, [backendOnline, userId]);

  const requestDeleteAllSessions = useCallback(() => {
    setConfirmRequest({
      title: userId ? 'Xoá toàn bộ lịch sử chat?' : 'Xoá các đoạn chat khách?',
      message: userId
        ? 'Mọi đoạn chat của tài khoản này sẽ bị xoá vĩnh viễn khỏi máy chủ, không thể khôi phục.'
        : 'Các đoạn chat khách đang hiển thị trên máy này sẽ bị xoá.',
      confirmLabel: 'Xoá tất cả',
      onConfirm: handleDeleteAllSessions,
    });
  }, [userId, handleDeleteAllSessions]);

  // Đoạn chat khách đang mở (chỉ ID) để server chuyển nội dung nó giữ tạm vào tài khoản
  // sau khi đăng nhập/đăng ký.
  const claimableSessionId = isGuest && activeSession && activeSession.messages.length > 0 ? activeSessionId : null;

  // Đăng nhập Google: chuyển cả trang sang backend → Google.
  const handleGoogleLogin = useCallback(() => {
    savePendingGuestClaim(claimableSessionId);
    window.location.assign(googleLoginUrl(claimableSessionId));
  }, [claimableSessionId]);

  // Nút Đăng nhập/Đăng ký: mở hộp thoại nếu có tài khoản riêng, nếu không thì sang Google.
  const handleLogin = useCallback((mode = 'login') => {
    if (auth.localAvailable) {
      setAuthDialog({ mode: mode === 'register' ? 'register' : 'login', claimSession: claimableSessionId });
    } else {
      handleGoogleLogin();
    }
  }, [auth.localAvailable, claimableSessionId, handleGoogleLogin]);

  // Đăng nhập/đăng ký tài khoản riêng xong (cookie phiên đã được đặt): nạp lại danh tính.
  const handleLocalSignedIn = useCallback(async (user) => {
    pendingClaimRef.current = authDialog?.claimSession || null;
    setAuthDialog(null);
    setError(null);
    const noticeText = securityNoticeText(user?.security_notice);
    if (noticeText) setSecurityNotice(noticeText);
    await refreshAuth();
  }, [authDialog, refreshAuth]);

  const handleLogout = useCallback(async () => {
    chatAbortRef.current?.abort();
    try {
      await apiLogout();
    } catch (err) {
      console.warn('Logout request failed:', err);
    }
    // Xóa cache của tài khoản trên máy này để người dùng sau không thấy lịch sử.
    clearLocalChatCache(userId);
    setProfileOpen(false);
    setSecurityNotice(null);
    setError(null);
    await refreshAuth();
  }, [userId, refreshAuth]);

  // Đổi mật khẩu/đăng xuất nơi khác làm phiên này hết hạn: nạp lại danh tính.
  const handleSessionChanged = useCallback(async () => {
    await refreshAuth();
  }, [refreshAuth]);

  const handleSaveProfile = useCallback(async (changes) => {
    const me = await updateProfile(changes);
    setAuth((prev) => ({ ...prev, user: me.user }));
  }, []);

  const sendQuestion = useCallback(
    async (userMessageText, modelConfig = null) => {
      const trimmedMessage = userMessageText.trim();
      if (!trimmedMessage || isLoading || requestInFlight.current) return false;
      // Chỉ để hiển thị sớm; server mới là nơi thực sự chặn khách vượt hạn mức.
      if (guestLimitReached) {
        setError('Bạn đã dùng hết số câu hỏi dành cho khách. Vui lòng đăng nhập hoặc tạo tài khoản để tiếp tục.');
        return false;
      }

      setError(null);
      setIsLoading(true);
      setStreamingStage('Đang tiếp nhận câu hỏi...');
      setStreamingDraft('');
      streamDraftBufferRef.current = '';
      streamShownLengthRef.current = 0;
      requestInFlight.current = true;
      const selectionAtSubmit = selectionSequence.current;
      const controller = new AbortController();
      chatAbortRef.current = controller;

      let currentSessionId = activeSessionId;
      let generatedSessionTitle = null;
      const createdLocalSession = !currentSessionId;

      // Tạo session local trước để user message xuất hiện ngay.
      if (!currentSessionId) {
        currentSessionId = generateId();
        generatedSessionTitle = deriveChatTitleFromFirstUserMessage(trimmedMessage);
        const newSession = {
          id: currentSessionId,
          title: generatedSessionTitle,
          createdAt: Date.now(),
          updatedAt: Date.now(),
          hidden: false,
          messages: [],
        };
        setSessions((prev) => [newSession, ...prev]);
        setActiveSessionId(currentSessionId);
      } else {
        const currentSession = sessions.find((s) => s.id === currentSessionId);
        if (currentSession && shouldGenerateSessionTitle(currentSession.title, currentSession.messages)) {
          generatedSessionTitle = deriveChatTitleFromFirstUserMessage(trimmedMessage);
        }
      }
      setStreamingSessionId(currentSessionId);

      // Append user message bằng functional update để không mutate React state.
      const currentSessionObj = sessions.find((s) => s.id === currentSessionId) || { messages: [] };
      const baseMessages = currentSessionObj.messages;
      const turn = prepareChatTurn({
        sessionId: currentSessionId, message: trimmedMessage, modelConfig,
        messages: baseMessages,
      });
      const userMsgObj = { role: 'user', content: trimmedMessage, pendingRequest: turn };
      setSessions((prev) =>
        prev.map((s) => {
          if (s.id === currentSessionId) {
            const title =
              generatedSessionTitle && shouldGenerateSessionTitle(s.title, s.messages)
                ? generatedSessionTitle
                : s.title;
            if (turn.isRetry) return { ...s, title, updatedAt: Date.now() };
            if (
              s.messages.length > 0 &&
              s.messages[s.messages.length - 1]?.role === 'user' &&
              s.messages[s.messages.length - 1]?.pendingRequest
            ) {
              return { ...s, title, messages: [...s.messages.slice(0, -1), userMsgObj], updatedAt: Date.now() };
            }
            return { ...s, title, messages: [...s.messages, userMsgObj], updatedAt: Date.now() };
          }
          return s;
        })
      );

      // Chỉ gửi sáu message gần nhất và hai field role/content để giới hạn payload.
      const history = turn.history;

      try {
        let data;
        try {
          data = await streamChatMessage({
            message: trimmedMessage,
            sessionId: currentSessionId,
            conversationHistory: history,
            requestId: turn.requestId,
            signal: controller.signal,
            llmProvider: modelConfig?.llmProvider,
            llmModel: modelConfig?.llmModel,
            allowModelFallback: modelConfig?.allowModelFallback,
            onStage: (stagePayload) => {
              if (stagePayload?.label) {
                setStreamingStage(stagePayload.label);
              }
            },
            onDelta: (deltaText) => {
              streamDraftBufferRef.current += deltaText;
              if (!streamRafRef.current) {
                const revealFrame = () => {
                  const target = streamDraftBufferRef.current;
                  const shown = prefersReducedMotion()
                    ? target.length
                    : nextRevealLength(streamShownLengthRef.current, target);
                  streamShownLengthRef.current = shown;
                  setStreamingDraft(target.slice(0, shown));
                  streamRafRef.current = shown < target.length ? requestAnimationFrame(revealFrame) : null;
                };
                streamRafRef.current = requestAnimationFrame(revealFrame);
              }
            },
            onReset: () => {
              streamDraftBufferRef.current = '';
              streamShownLengthRef.current = 0;
              if (streamRafRef.current) {
                cancelAnimationFrame(streamRafRef.current);
                streamRafRef.current = null;
              }
              setStreamingDraft('');
            },
          });
          // Nhả nốt phần chữ còn chờ trước khi thay bằng câu trả lời hoàn chỉnh, tránh cú
          // nhảy cuối; giới hạn thời gian chờ để không giữ câu trả lời lâu.
          await waitForStreamReveal(streamShownLengthRef, streamDraftBufferRef);
        } catch (streamErr) {
          if (streamErr?.status === 404 || streamErr?.status === 405) {
            data = await sendChatMessage({
              message: trimmedMessage,
              sessionId: currentSessionId,
              conversationHistory: history,
              requestId: turn.requestId,
              signal: controller.signal,
              llmProvider: modelConfig?.llmProvider,
              llmModel: modelConfig?.llmModel,
              allowModelFallback: modelConfig?.allowModelFallback,
            });
          } else {
            throw streamErr;
          }
        }

        // Backend có thể canonicalize session ID; cập nhật cả state và active ID.
        const responseSessionId = data.session_id || currentSessionId;
        if (responseSessionId !== currentSessionId) {
          setStreamingSessionId(responseSessionId);
          setSessions((prev) =>
            prev.map((s) => {
              if (s.id === currentSessionId) {
                return { ...s, id: responseSessionId };
              }
              return s;
            })
          );
          if (selectionAtSubmit === selectionSequence.current) setActiveSessionId(responseSessionId);
        }

        if (backendOnline && userId && generatedSessionTitle) {
          try {
            await apiRenameSession(responseSessionId, generatedSessionTitle);
          } catch (err) {
            console.warn('Failed to sync generated session title:', err);
          }
        }

        // Giữ toàn bộ response data để ChatMessage render source/metadata (chống nhân đôi nếu đã đồng bộ từ DB).
        const assistantMsgObj = { role: 'assistant', content: data.answer, data };
        setSessions((prev) =>
          prev.map((s) => {
            if (s.id === currentSessionId || s.id === responseSessionId) {
              const completed = s.messages.map((m) => {
                if (m.pendingRequest?.requestId !== turn.requestId) return m;
                const message = { ...m };
                delete message.pendingRequest;
                return message;
              });
              const tailMsg = completed[completed.length - 1];
              if (tailMsg?.role === 'assistant' && tailMsg?.content === data.answer) {
                return { ...s, messages: completed };
              }
              return { ...s, messages: [...completed, assistantMsgObj] };
            }
            return s;
          })
        );
        // Cập nhật số câu khách còn lại theo bộ đếm của server.
        if (!userId) refreshAuth();
        return true;
      } catch (err) {
        if (err?.isCanceled) {
          setSessions((prev) => {
            const next = [];
            for (const s of prev) {
              if (s.id !== currentSessionId) {
                next.push(s);
                continue;
              }
              const remainingMessages = s.messages.filter(
                (m) => m.pendingRequest?.requestId !== turn.requestId,
              );
              if (createdLocalSession && remainingMessages.length === 0) {
                continue;
              }
              next.push({ ...s, messages: remainingMessages });
            }
            return next;
          });
          if (createdLocalSession && selectionAtSubmit === selectionSequence.current) {
            setActiveSessionId(null);
          }
          return false;
        }
        // Danh tính/hạn mức thay đổi phía server (hết lượt khách, phiên hết hạn): đồng bộ lại.
        if (['guest_limit_reached', 'guest_session_required', 'login_required'].includes(err?.code)) {
          refreshAuth();
        }
        if (selectionAtSubmit !== selectionSequence.current) return false;
        // Hết lượt khách đã có banner riêng phía trên ô nhập; không lặp lại thành hộp lỗi.
        if (err?.code !== 'guest_limit_reached') {
          setError(err?.message || 'Backend không thể xử lý yêu cầu. Vui lòng thử lại.');
        }

        if (shouldTreatChatErrorAsDisconnected(err)) {
          const health = await checkBackendHealth({ timeoutMs: HEALTH_TIMING.timeoutMs });
          setConnectionStatus(classifyHealthResult(health));
        } else {
          setConnectionStatus((prev) => {
            if (prev.state === CONNECTION_STATES.DISCONNECTED || prev.state === CONNECTION_STATES.RECOVERING) {
              return {
                state: CONNECTION_STATES.CONNECTED,
                message: 'Backend đã kết nối.',
                health: prev.health,
                reason: null,
              };
            }
            return prev;
          });
        }
        return false;
      } finally {
        if (chatAbortRef.current === controller) chatAbortRef.current = null;
        if (streamRafRef.current) {
          cancelAnimationFrame(streamRafRef.current);
          streamRafRef.current = null;
        }
        streamDraftBufferRef.current = '';
        streamShownLengthRef.current = 0;
        setStreamingSessionId(null);
        setStreamingStage('');
        setStreamingDraft('');
        setIsLoading(false);
        requestInFlight.current = false;
      }
    },
    [activeSessionId, sessions, isLoading, backendOnline, userId, guestLimitReached, refreshAuth]
  );

  const handleCancelRequest = useCallback(() => {
    chatAbortRef.current?.abort();
  }, []);

  const handleToggleSidebar = useCallback(() => {
    setSidebarOpen((open) => !open);
  }, []);

  const handleSubmit = useCallback(async (text, selectedModelConfig) => {
    const selectionAtSubmit = selectionSequence.current;
    const effectiveModelConfig = selectedModelConfig ?? modelConfig;
    // Xóa thanh nhập liệu ngay lập tức khi gửi thành công lên hàng đợi để phản hồi xúc giác tức thì;
    // khôi phục lại nội dung nếu lượt gửi thất bại và người dùng chưa gõ câu mới.
    const previousText = text;
    setMessage('');
    const success = await sendQuestion(text, effectiveModelConfig);
    if (!success && selectionAtSubmit === selectionSequence.current) {
      setMessage((curr) => (curr ? curr : previousText));
    }
  }, [sendQuestion, modelConfig]);

  const handleStarterQuestion = useCallback(
    (promptText) => handleSubmit(promptText, modelConfig),
    [handleSubmit, modelConfig],
  );

  const isActiveSessionStreaming = isLoading && activeSessionId === streamingSessionId;

  // Sidebar và ChatWindow dùng cùng state owner để session selection nhất quán.
  return (
    <div className="app-layout">
      <Sidebar
        sessions={sessions}
        activeSessionId={activeSessionId}
        sidebarOpen={sidebarOpen}
        backendOnline={backendOnline}
        connectionStatus={connectionStatus}
        onNewChat={handleNewChat}
        onSelectSession={handleSelectSession}
        onRenameSession={handleRenameSession}
        onHideSession={handleHideSession}
        onDeleteSession={requestDeleteSession}
        onClearLocalHistory={handleClearLocalHistory}
        historyHidden={historyHiddenAt !== null}
        historyHiddenAt={historyHiddenAt}
        onHideAllSessions={handleHideAllSessions}
        onShowHistory={handleShowHistory}
        onDeleteAllSessions={requestDeleteAllSessions}
        onToggleSidebar={handleToggleSidebar}
        auth={auth}
        onLogin={handleLogin}
        onOpenProfile={() => setProfileOpen(true)}
        onOpenAdmin={() => setAdminOpen(true)}
        onLogout={handleLogout}
      />
      <ChatWindow
        chatHistory={chatHistory}
        isLoading={isActiveSessionStreaming}
        isRequestInFlight={isLoading}
        loadingMessages={loadingMessages}
        streamingStage={isActiveSessionStreaming ? streamingStage : ''}
        streamingDraft={isActiveSessionStreaming ? streamingDraft : ''}
        error={error}
        onDismissError={() => setError(null)}
        message={message}
        setMessage={setMessage}
        onSubmit={handleSubmit}
        onCancel={handleCancelRequest}
        onSendQuestion={handleStarterQuestion}
        sidebarOpen={sidebarOpen}
        onToggleSidebar={handleToggleSidebar}
        modelConfig={modelConfig}
        onModelConfigChange={setModelConfig}
        backendOnline={backendOnline}
        modelCatalogKey={`${auth.user?.id || 'guest'}:${auth.user?.role || ''}`}
        guestLimitReached={guestLimitReached}
        guestQuota={isGuest ? auth.guest : null}
        loginAvailable={auth.loginAvailable}
        onLogin={handleLogin}
        canRateAnswers={Boolean(userId) && backendOnline}
      />
      <ConnectionStatus connectionState={resolveConnectionState(connectionStatus, backendOnline)} />
      {confirmRequest && (
        <ConfirmDialog
          title={confirmRequest.title}
          message={confirmRequest.message}
          confirmLabel={confirmRequest.confirmLabel}
          onCancel={closeConfirm}
          onConfirm={() => {
            closeConfirm();
            confirmRequest.onConfirm();
          }}
        />
      )}
      {adminOpen && (auth.user?.role === 'owner' || auth.user?.role === 'admin') && (
        <AdminConsole viewer={auth.user} onClose={() => setAdminOpen(false)} />
      )}
      {profileOpen && auth.user && (
        <ProfileDialog
          user={auth.user}
          onClose={() => setProfileOpen(false)}
          onSave={handleSaveProfile}
          onSessionChanged={handleSessionChanged}
        />
      )}
      {authDialog && !auth.user && (
        <AuthDialog
          initialMode={authDialog.mode}
          googleAvailable={auth.googleAvailable}
          signupAvailable={auth.signupAvailable}
          claimSession={authDialog.claimSession}
          onGoogle={handleGoogleLogin}
          onSignedIn={handleLocalSignedIn}
          onClose={() => setAuthDialog(null)}
        />
      )}
      {securityNotice && auth.user && (
        <div className="security-notice" role="alert">
          <svg width="18" height="18" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
            <path strokeLinecap="round" strokeLinejoin="round" d="M12 3l8 3v6c0 4.5-3.4 8.3-8 9-4.6-.7-8-4.5-8-9V6l8-3zM12 8v5M12 16h.01" />
          </svg>
          <p>{securityNotice}</p>
          <button type="button" className="profile-close" onClick={() => setSecurityNotice(null)} aria-label="Đóng thông báo">
            <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M6 6l12 12M18 6L6 18" />
            </svg>
          </button>
        </div>
      )}
    </div>
  );
}
