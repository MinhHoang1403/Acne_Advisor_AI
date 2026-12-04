export const PENDING_CONNECTION_STATES = new Set(['checking', 'recovering']);

// Trạng thái kết nối rút gọn từ health check; mặc định suy ra từ backendOnline.
export function resolveConnectionState(connectionStatus, backendOnline) {
  return connectionStatus?.state || (backendOnline ? 'connected' : 'disconnected');
}

export function compactConnectionLabel(connectionState) {
  if (connectionState === 'connected') return 'Đang hoạt động';
  if (connectionState === 'degraded') return 'Kết nối hạn chế';
  return 'Đang chờ kết nối';
}
