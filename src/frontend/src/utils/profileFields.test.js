import assert from 'node:assert/strict';
import test from 'node:test';

import {
  buildProfileChanges,
  displayDateToIso,
  isoToDisplayDate,
  profileDraftFrom,
  validateProfileDraft,
} from './profileFields.js';

const user = { display_name: 'Hoàng', birth_date: '2003-03-14', gender: null, skin_type: 'oily', interests: null, bio: null };

test('profile draft only sends changed fields and clears emptied ones with null', () => {
  const draft = profileDraftFrom(user);
  assert.equal(draft.birth_date, '14/03/2003');
  assert.deepEqual(buildProfileChanges(user, draft), {});
  assert.deepEqual(buildProfileChanges(user, { ...draft, birth_date: '01/02/2004' }), { birth_date: '2004-02-01' });
  assert.deepEqual(
    buildProfileChanges(user, { ...draft, birth_date: '', gender: 'male', interests: '  đọc sách ' }),
    { birth_date: null, gender: 'male', interests: 'đọc sách' },
  );
});

test('profile validation rejects empty names and impossible birth dates', () => {
  const today = new Date('2026-12-05T00:00:00Z');
  const draft = profileDraftFrom(user);
  assert.equal(validateProfileDraft(draft, today), null);
  assert.match(validateProfileDraft({ ...draft, display_name: '  ' }, today), /không được để trống/);
  assert.match(validateProfileDraft({ ...draft, birth_date: '01/01/2027' }, today), /Ngày sinh/);
  assert.match(validateProfileDraft({ ...draft, birth_date: '31/12/1899' }, today), /Ngày sinh/);
  assert.match(validateProfileDraft({ ...draft, birth_date: '31/02/2003' }, today), /Ngày sinh/);
  assert.match(validateProfileDraft({ ...draft, birth_date: '14/03' }, today), /Ngày sinh/);
  assert.match(validateProfileDraft({ ...draft, interests: 'x'.repeat(301) }, today), /Sở thích/);
});

test('birth date converts between dd/mm/yyyy and real ISO dates', () => {
  assert.equal(isoToDisplayDate('2003-03-14'), '14/03/2003');
  assert.equal(displayDateToIso('29/02/2024'), '2024-02-29');
  assert.equal(displayDateToIso('29/02/2023'), null);
});

test('local accounts edit their optional email, Google accounts never send it', async () => {
  const { buildProfileChanges, profileDraftFrom, validateProfileDraft } = await import('./profileFields.js');
  const local = { auth_provider: 'local', display_name: 'Hoang', email: null };
  const draft = { ...profileDraftFrom(local), email: 'me@example.com' };
  assert.deepEqual(buildProfileChanges(local, draft), { email: 'me@example.com' });
  assert.ok(validateProfileDraft({ ...draft, email: 'sai' }));

  const google = { auth_provider: 'google', display_name: 'Lan', email: 'lan@example.com' };
  assert.equal('email' in profileDraftFrom(google), false);
  assert.deepEqual(buildProfileChanges(google, { ...profileDraftFrom(google), email: 'x@example.com' }), {});
});
