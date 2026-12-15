// Danh sách lựa chọn và giới hạn của hồ sơ cá nhân; khớp với kiểm tra ở `PATCH /auth/me`.
import { validateOptionalEmail } from './authFields.js';

export const DISPLAY_NAME_MAX_CHARS = 60;
export const INTERESTS_MAX_CHARS = 300;
export const BIO_MAX_CHARS = 500;

export const GENDER_OPTIONS = [
  { value: 'female', label: 'Nữ' },
  { value: 'male', label: 'Nam' },
  { value: 'other', label: 'Khác' },
];

export const SKIN_TYPE_OPTIONS = [
  { value: 'oily', label: 'Da dầu' },
  { value: 'dry', label: 'Da khô' },
  { value: 'combination', label: 'Da hỗn hợp' },
  { value: 'normal', label: 'Da thường' },
  { value: 'sensitive', label: 'Da nhạy cảm' },
];

/** '2003-03-14' → '14/03/2003' để hiển thị. */
export function isoToDisplayDate(iso) {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(String(iso ?? ''));
  return match ? `${match[3]}/${match[2]}/${match[1]}` : '';
}

/** 'dd/mm/yyyy' → 'yyyy-mm-dd'; null nếu không phải ngày có thật. */
export function displayDateToIso(display) {
  const match = /^(\d{2})\/(\d{2})\/(\d{4})$/.exec(String(display ?? '').trim());
  if (!match) return null;
  const [, day, month, year] = match;
  const date = new Date(Date.UTC(Number(year), Number(month) - 1, Number(day)));
  if (date.getUTCDate() !== Number(day) || date.getUTCMonth() !== Number(month) - 1) return null;
  return `${year}-${month}-${day}`;
}

const EDITABLE_FIELDS = ['display_name', 'birth_date', 'gender', 'skin_type', 'interests', 'bio'];

/** Giá trị ban đầu của form từ hồ sơ server (null → chuỗi rỗng cho input có kiểm soát). */
// Tài khoản riêng tự sửa được email (không bắt buộc); email Google do Google quản lý.
function editableFieldsFor(user) {
  return user?.auth_provider === 'local' ? [...EDITABLE_FIELDS, 'email'] : EDITABLE_FIELDS;
}

export function profileDraftFrom(user) {
  const draft = Object.fromEntries(editableFieldsFor(user).map((name) => [name, user?.[name] ?? '']));
  draft.birth_date = isoToDisplayDate(user?.birth_date);
  return draft;
}

/** Các trường đã đổi so với hồ sơ hiện tại; chuỗi rỗng được gửi là null để xoá giá trị. */
export function buildProfileChanges(user, draft) {
  const changes = {};
  for (const name of editableFieldsFor(user)) {
    const raw = String(draft[name] ?? '').trim();
    // Ngày sinh hiển thị dd/mm/yyyy nhưng gửi lên server dạng ISO.
    const next = name === 'birth_date' && raw ? displayDateToIso(raw) ?? raw : raw;
    const current = String(user?.[name] ?? '').trim();
    if (next !== current) changes[name] = next || null;
  }
  return changes;
}

/** Lỗi phía client trước khi gửi; server vẫn kiểm tra lại. */
export function validateProfileDraft(draft, today = new Date()) {
  const name = String(draft.display_name ?? '').trim();
  if (!name) return 'Tên hiển thị không được để trống.';
  if (name.length > DISPLAY_NAME_MAX_CHARS) return `Tên hiển thị tối đa ${DISPLAY_NAME_MAX_CHARS} ký tự.`;
  if (String(draft.birth_date ?? '').trim()) {
    const iso = displayDateToIso(draft.birth_date);
    const todayIso = today.toISOString().slice(0, 10);
    if (!iso || iso < '1900-01-01' || iso > todayIso) return 'Ngày sinh không hợp lệ (dd/mm/yyyy).';
  }
  if (String(draft.interests ?? '').trim().length > INTERESTS_MAX_CHARS) {
    return `Sở thích tối đa ${INTERESTS_MAX_CHARS} ký tự.`;
  }
  if (String(draft.bio ?? '').trim().length > BIO_MAX_CHARS) return `Giới thiệu tối đa ${BIO_MAX_CHARS} ký tự.`;
  const emailError = validateOptionalEmail(draft.email);
  if (emailError) return emailError;
  return null;
}
