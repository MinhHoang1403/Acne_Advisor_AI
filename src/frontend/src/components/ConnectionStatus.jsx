import { compactConnectionLabel } from '../utils/connectionState.js';

// Huy hiệu nhỏ cố định ở góc trên bên phải màn hình, độc lập với sidebar.
export default function ConnectionStatus({ connectionState }) {
  const label = compactConnectionLabel(connectionState);
  return (
    <div className={`connection-status connection-status-${connectionState}`} role="status" title={label}>
      <span className="connection-status-dot" aria-hidden="true" />
      <span className="connection-status-label">{label}</span>
    </div>
  );
}
