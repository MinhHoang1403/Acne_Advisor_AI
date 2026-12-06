import { useCallback, useEffect, useRef, useState } from 'react';
import {
  deleteDocument,
  fetchKnowledge,
  updateDocument,
  uploadDocument,
} from '../api/adminApi.js';
import {
  JOB_KIND_LABELS,
  JOB_STEPS,
  documentTypeLabel,
  formatBytes,
  formatDateTime,
  formatNumber,
  isJobActive,
  isSupportedDocument,
  jobStepIndex,
  titleFromFilename,
} from '../utils/adminFormat.js';

// Tab "Bộ tài liệu": xem kho đang phục vụ, nạp thêm tài liệu (mọi admin), sửa/xóa tài liệu
// đã nạp (chỉ admin chính). Mỗi thay đổi chạy nền: build kho mới trên bản riêng, kiểm tra
// xong mới chuyển; lỗi thì kho cũ giữ nguyên. Tài liệu gốc luôn bị khóa.

const POLL_MS = 2500;
const EMPTY_FIELDS = { title: '', authority: '', originalUrl: '' };

function FileIcon({ filename }) {
  return (
    <span className="library-file-icon" aria-hidden="true">
      {documentTypeLabel(filename)}
    </span>
  );
}

function validateFile(file, data) {
  if (!file) return null;
  if (!isSupportedDocument(file.name, data.supported_types)) {
    return 'Định dạng chưa hỗ trợ. Hãy dùng PDF, DOCX, TXT, Markdown hoặc JSON.';
  }
  if (file.size === 0) return 'Tệp đang trống.';
  if (file.size > data.max_upload_bytes) return `Tệp vượt quá ${formatBytes(data.max_upload_bytes)}.`;
  return null;
}

function validateUrl(url) {
  const value = url.trim();
  if (value && !/^https?:\/\//i.test(value)) return 'Đường dẫn phải bắt đầu bằng http:// hoặc https://.';
  return null;
}

function DocumentFields({ idPrefix, fields, onChange, disabled, titleRequired }) {
  const update = (name) => (event) => onChange({ ...fields, [name]: event.target.value });
  return (
    <div className="library-fields">
      <div className="profile-field library-field-wide">
        <label htmlFor={`${idPrefix}-title`} className="profile-label">
          Tên tài liệu{titleRequired ? '' : ' (để trống nếu giữ nguyên)'}
        </label>
        <input
          id={`${idPrefix}-title`}
          className="profile-input"
          value={fields.title}
          maxLength={200}
          onChange={update('title')}
          disabled={disabled}
        />
      </div>
      <div className="profile-field">
        <label htmlFor={`${idPrefix}-authority`} className="profile-label">Nguồn / đơn vị ban hành</label>
        <input
          id={`${idPrefix}-authority`}
          className="profile-input"
          value={fields.authority}
          maxLength={200}
          placeholder="Ví dụ: Bộ Y tế"
          onChange={update('authority')}
          disabled={disabled}
        />
      </div>
      <div className="profile-field">
        <label htmlFor={`${idPrefix}-url`} className="profile-label">Đường dẫn gốc</label>
        <input
          id={`${idPrefix}-url`}
          className="profile-input"
          type="url"
          value={fields.originalUrl}
          placeholder="https://…"
          onChange={update('originalUrl')}
          disabled={disabled}
        />
      </div>
    </div>
  );
}

function UploadCard({ data, locked, onSubmitted, notify }) {
  const [file, setFile] = useState(null);
  const [fields, setFields] = useState(EMPTY_FIELDS);
  const [dragging, setDragging] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState(null);
  const inputRef = useRef(null);

  const choose = (picked) => {
    if (!picked) return;
    const problem = validateFile(picked, data);
    setError(problem);
    if (problem) return;
    setFile(picked);
    setFields((prev) => ({ ...prev, title: prev.title || titleFromFilename(picked.name) }));
  };

  const reset = () => {
    setFile(null);
    setFields(EMPTY_FIELDS);
    setError(null);
    if (inputRef.current) inputRef.current.value = '';
  };

  const submit = async (event) => {
    event.preventDefault();
    const problem = validateFile(file, data) || validateUrl(fields.originalUrl);
    if (problem || !file) {
      setError(problem || 'Vui lòng chọn tệp tài liệu.');
      return;
    }
    if (!fields.title.trim()) {
      setError('Vui lòng nhập tên tài liệu.');
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const job = await uploadDocument({ file, ...fields });
      notify('ok', `Đã nhận “${job.title}”. Hệ thống đang nạp vào kho.`);
      reset();
      onSubmitted();
    } catch (err) {
      setError(err.message || 'Không nạp được tài liệu.');
    } finally {
      setSubmitting(false);
    }
  };

  const disabled = locked || submitting;

  return (
    <form className="library-upload" onSubmit={submit} noValidate>
      <div
        className={`library-dropzone ${dragging ? 'library-dropzone-active' : ''} ${disabled ? 'library-dropzone-disabled' : ''}`}
        onDragOver={(event) => {
          event.preventDefault();
          if (!disabled) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          if (!disabled) choose(event.dataTransfer.files?.[0]);
        }}
      >
        <input
          ref={inputRef}
          type="file"
          className="library-file-input"
          accept={data.supported_types.join(',')}
          onChange={(event) => choose(event.target.files?.[0])}
          disabled={disabled}
          tabIndex={-1}
          aria-hidden="true"
        />
        {file ? (
          <div className="library-picked">
            <FileIcon filename={file.name} />
            <div className="library-picked-text">
              <span className="library-picked-name" title={file.name}>{file.name}</span>
              <span className="library-picked-size">{formatBytes(file.size)}</span>
            </div>
            <button type="button" className="admin-icon-btn" onClick={reset} disabled={submitting} aria-label="Bỏ chọn tệp">
              <svg width="15" height="15" fill="none" viewBox="0 0 24 24" stroke="currentColor" aria-hidden="true">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M6 6l12 12M18 6L6 18" />
              </svg>
            </button>
          </div>
        ) : (
          <div className="library-drop-copy">
            <svg width="22" height="22" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" d="M12 16V4m0 0l-4 4m4-4l4 4M4 16v2a2 2 0 002 2h12a2 2 0 002-2v-2" />
            </svg>
            <p>
              Kéo tệp vào đây hoặc{' '}
              <button type="button" className="library-pick-link" onClick={() => inputRef.current?.click()} disabled={disabled}>
                chọn tệp
              </button>
            </p>
            <span className="library-drop-hint">
              PDF, DOCX, TXT, Markdown, JSON · tối đa {formatBytes(data.max_upload_bytes)}
            </span>
          </div>
        )}
      </div>

      {file && (
        <DocumentFields idPrefix="upload" fields={fields} onChange={setFields} disabled={submitting} titleRequired />
      )}

      {error && <p className="profile-status profile-status-error" role="alert">{error}</p>}
      {locked && !file && (
        <p className="admin-note">Đang có một lần cập nhật kho chạy. Bạn có thể nạp tiếp khi lần đó xong.</p>
      )}

      {file && (
        <div className="library-upload-actions">
          <button type="submit" className="admin-btn admin-btn-primary" disabled={disabled}>
            {submitting ? 'Đang tải lên…' : 'Nạp vào kho'}
          </button>
        </div>
      )}
    </form>
  );
}

function JobProgress({ job }) {
  const current = jobStepIndex(job);
  return (
    <section className="library-job" aria-live="polite" aria-label="Tiến trình cập nhật kho">
      <div className="library-job-head">
        <span className="library-spinner" aria-hidden="true" />
        <div>
          <p className="library-job-title">
            {JOB_KIND_LABELS[job.kind]}: {job.title || job.source_id}
          </p>
          <p className="library-job-message">
            {job.stage === 'rolling_back' ? job.message : 'Kho đang phục vụ vẫn giữ nguyên cho tới khi kho mới được kiểm tra xong.'}
          </p>
        </div>
      </div>
      <ol className="library-steps">
        {JOB_STEPS.map((step, index) => {
          const state = index < current ? 'done' : index === current ? 'current' : 'pending';
          return (
            <li key={step.stage} className={`library-step library-step-${state}`}>
              <span className="library-step-mark" aria-hidden="true">
                {state === 'done' ? (
                  <svg width="12" height="12" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="3">
                    <path strokeLinecap="round" strokeLinejoin="round" d="M5 13l4 4L19 7" />
                  </svg>
                ) : null}
              </span>
              <span>{step.label}</span>
              <span className="sr-only">
                {state === 'done' ? ' (xong)' : state === 'current' ? ' (đang chạy)' : ''}
              </span>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

function DocumentRow({ document, canEdit, locked, requestConfirm, notify, onSubmitted }) {
  const [editing, setEditing] = useState(false);
  const [fields, setFields] = useState(EMPTY_FIELDS);
  const [replacement, setReplacement] = useState(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState(null);
  const editable = canEdit && !document.protected;

  const startEdit = () => {
    setFields({
      title: document.title,
      authority: document.authority,
      originalUrl: document.original_url.startsWith('http') ? document.original_url : '',
    });
    setReplacement(null);
    setError(null);
    setEditing(true);
  };

  const save = async (event) => {
    event.preventDefault();
    const urlProblem = validateUrl(fields.originalUrl);
    if (urlProblem) {
      setError(urlProblem);
      return;
    }
    // Chỉ gửi trường thật sự đổi để server không build lại khi không cần.
    const changes = {
      title: fields.title.trim() !== document.title ? fields.title : '',
      authority: fields.authority.trim() !== document.authority ? fields.authority : '',
      originalUrl: fields.originalUrl.trim() !== document.original_url ? fields.originalUrl : '',
      file: replacement,
    };
    if (!changes.title.trim() && !changes.authority.trim() && !changes.originalUrl.trim() && !replacement) {
      setError('Chưa có thay đổi nào.');
      return;
    }
    setSaving(true);
    setError(null);
    try {
      await updateDocument(document.source_id, changes);
      notify('ok', `Đang cập nhật “${document.title}” trong kho.`);
      setEditing(false);
      onSubmitted();
    } catch (err) {
      setError(err.message || 'Không lưu được thay đổi.');
    } finally {
      setSaving(false);
    }
  };

  const confirmDelete = () =>
    requestConfirm({
      title: 'Xóa tài liệu khỏi kho?',
      message: `“${document.title}” sẽ bị gỡ khỏi kho tri thức và trợ lý không dùng tài liệu này để trả lời nữa. Kho được build lại không có tài liệu này; nếu có lỗi, kho hiện tại được giữ nguyên.`,
      confirmLabel: 'Xóa tài liệu',
      onConfirm: async () => {
        try {
          await deleteDocument(document.source_id);
          notify('ok', `Đang gỡ “${document.title}” khỏi kho.`);
          onSubmitted();
        } catch (err) {
          notify('error', err.message || 'Không xóa được tài liệu.');
        }
      },
    });

  return (
    <li className={`library-doc ${editing ? 'library-doc-editing' : ''}`}>
      <div className="library-doc-row">
        <FileIcon filename={document.filename} />
        <div className="admin-row-main">
          <div className="admin-row-title">
            <span className="admin-row-name" title={document.title}>{document.title}</span>
            {document.protected ? (
              <span className="library-tag library-tag-locked" title="Tài liệu gốc của hệ thống, không sửa hoặc xóa tại đây">
                <svg width="11" height="11" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2.2" aria-hidden="true">
                  <path strokeLinecap="round" strokeLinejoin="round" d="M7 11V7a5 5 0 0110 0v4M5 11h14v10H5z" />
                </svg>
                Tài liệu gốc
              </span>
            ) : (
              <span className="library-tag">Đã nạp</span>
            )}
          </div>
          <p className="admin-row-meta">
            {document.authority && <span title={document.authority}>{document.authority}</span>}
            {document.authority && <span className="admin-dot" aria-hidden="true">·</span>}
            <span>
              {document.chunk_count == null ? 'Chưa có trong kho đang phục vụ' : `${formatNumber(document.chunk_count)} đoạn`}
            </span>
            {document.size_bytes != null && (
              <>
                <span className="admin-dot" aria-hidden="true">·</span>
                <span>{formatBytes(document.size_bytes)}</span>
              </>
            )}
            {document.version_date && (
              <>
                <span className="admin-dot" aria-hidden="true">·</span>
                <span>{document.version_date}</span>
              </>
            )}
          </p>
        </div>
        {editable && !editing && (
          <div className="admin-row-actions">
            <button type="button" className="admin-btn" onClick={startEdit} disabled={locked}>Sửa</button>
            <button
              type="button"
              className="admin-icon-btn admin-icon-danger"
              onClick={confirmDelete}
              disabled={locked}
              aria-label={`Xóa tài liệu ${document.title}`}
              title="Xóa tài liệu"
            >
              <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
                <path strokeLinecap="round" strokeLinejoin="round" d="M19 7l-.87 12.14A2 2 0 0116.13 21H7.87a2 2 0 01-1.99-1.86L5 7m5 4v6m4-6v6M4 7h16M9 7V4a1 1 0 011-1h4a1 1 0 011 1v3" />
              </svg>
            </button>
          </div>
        )}
      </div>

      {editing && (
        <form className="library-edit" onSubmit={save} noValidate>
          <DocumentFields
            idPrefix={`edit-${document.source_id}`}
            fields={fields}
            onChange={setFields}
            disabled={saving}
            titleRequired
          />
          <div className="profile-field">
            <label htmlFor={`replace-${document.source_id}`} className="profile-label">
              Thay tệp mới (không bắt buộc)
            </label>
            <input
              id={`replace-${document.source_id}`}
              type="file"
              className="library-replace-input"
              onChange={(event) => setReplacement(event.target.files?.[0] || null)}
              disabled={saving}
            />
          </div>
          {error && <p className="profile-status profile-status-error" role="alert">{error}</p>}
          <div className="library-upload-actions">
            <button type="button" className="profile-cancel" onClick={() => setEditing(false)} disabled={saving}>Huỷ</button>
            <button type="submit" className="admin-btn admin-btn-primary" disabled={saving || locked}>
              {saving ? 'Đang lưu…' : 'Lưu và cập nhật kho'}
            </button>
          </div>
        </form>
      )}
    </li>
  );
}

const STATUS_LABELS = {
  queued: 'Đang chờ',
  running: 'Đang chạy',
  succeeded: 'Thành công',
  failed: 'Không thành công',
};

function JobHistory({ jobs }) {
  const finished = jobs.filter((job) => !isJobActive(job)).slice(0, 6);
  if (finished.length === 0) return null;
  return (
    <section className="library-section" aria-labelledby="library-history-title">
      <h3 id="library-history-title" className="library-section-title">Lịch sử cập nhật</h3>
      <ul className="library-history">
        {finished.map((job) => (
          <li key={job.id} className="library-history-item">
            <span className={`library-status library-status-${job.status}`}>{STATUS_LABELS[job.status]}</span>
            <div className="library-history-main">
              <p className="library-history-title">
                {JOB_KIND_LABELS[job.kind]}: {job.title || job.source_id}
              </p>
              <p className="admin-row-meta">
                <span>{job.actor}</span>
                <span className="admin-dot" aria-hidden="true">·</span>
                <span>{formatDateTime(job.finished_at || job.created_at)}</span>
                {job.status === 'failed' && (
                  <>
                    <span className="admin-dot" aria-hidden="true">·</span>
                    <span>{job.message}</span>
                  </>
                )}
              </p>
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}

export default function KnowledgeLibrary({ requestConfirm, notify }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const watchedJobRef = useRef(null);

  const load = useCallback(async () => {
    try {
      const next = await fetchKnowledge();
      setData(next);
      setError(null);
      const active = next.jobs.find(isJobActive);
      const watched = watchedJobRef.current;
      if (watched && (!active || active.id !== watched)) {
        // Lần cập nhật vừa theo dõi đã kết thúc: báo kết quả một lần.
        const done = next.jobs.find((job) => job.id === watched);
        if (done?.status === 'succeeded') notify('ok', `Kho đã cập nhật: ${JOB_KIND_LABELS[done.kind].toLowerCase()} “${done.title}”.`);
        if (done?.status === 'failed') notify('error', `${JOB_KIND_LABELS[done.kind]} “${done.title}” không thành công. Kho cũ được giữ nguyên.`);
      }
      watchedJobRef.current = active?.id || null;
    } catch (err) {
      setError(err.message || 'Không tải được bộ tài liệu.');
    }
  }, [notify]);

  useEffect(() => {
    const timer = setTimeout(load, 0);
    return () => clearTimeout(timer);
  }, [load]);

  const activeJob = data?.jobs.find(isJobActive) || null;

  useEffect(() => {
    if (!activeJob) return undefined;
    const timer = setInterval(load, POLL_MS);
    return () => clearInterval(timer);
  }, [activeJob, load]);

  if (error && !data) {
    return (
      <div className="admin-empty" role="alert">
        <p>{error}</p>
        <button type="button" className="admin-btn" onClick={load}>Thử lại</button>
      </div>
    );
  }
  if (!data) return <div className="admin-loading" aria-live="polite">Đang tải bộ tài liệu…</div>;

  const build = data.active_build || {};
  const locked = Boolean(activeJob);

  return (
    <div className="admin-panel">
      <div className="admin-toolbar">
        <p className="admin-summary">
          <strong>{formatNumber(data.documents.length)}</strong> tài liệu
          <span className="admin-dot" aria-hidden="true">·</span>
          <strong>{formatNumber(build.knowledge_chunks)}</strong> đoạn đang phục vụ
          {build.created_at && (
            <>
              <span className="admin-dot" aria-hidden="true">·</span>
              <span>Cập nhật {formatDateTime(build.created_at)}</span>
            </>
          )}
        </p>
        {build.build_id && (
          <span className="library-build" title="Mã phiên bản kho đang phục vụ">Kho {build.build_id.slice(0, 8)}</span>
        )}
      </div>

      {activeJob && <JobProgress job={activeJob} />}

      <section className="library-section" aria-labelledby="library-upload-title">
        <h3 id="library-upload-title" className="library-section-title">Nạp thêm tài liệu</h3>
        <UploadCard data={data} locked={locked} onSubmitted={load} notify={notify} />
      </section>

      <section className="library-section" aria-labelledby="library-docs-title">
        <h3 id="library-docs-title" className="library-section-title">Tài liệu trong kho</h3>
        {!data.can_edit && (
          <p className="admin-note">Admin phụ có thể nạp thêm tài liệu. Sửa và xóa tài liệu do admin chính thực hiện.</p>
        )}
        <ul className="admin-list" aria-label="Tài liệu trong kho">
          {data.documents.map((document) => (
            <DocumentRow
              key={document.source_id}
              document={document}
              canEdit={data.can_edit}
              locked={locked}
              requestConfirm={requestConfirm}
              notify={notify}
              onSubmitted={load}
            />
          ))}
        </ul>
      </section>

      <JobHistory jobs={data.jobs} />
    </div>
  );
}
