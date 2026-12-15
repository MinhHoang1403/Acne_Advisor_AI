import assert from 'node:assert/strict';
import test from 'node:test';

import {
  passwordLength,
  recoveryCodeFileText,
  securityNoticeText,
  validateNewPassword,
  validateOptionalEmail,
  validateRecoveryCode,
  validateUsername,
} from './authFields.js';

test('username rules match the server', () => {
  assert.equal(validateUsername('Hoang.Nguyen'), null);
  assert.equal(validateUsername('a_b-c.d'), null);
  for (const bad of ['', 'ab', 'a'.repeat(33), '-hoang', 'hoang.', 'a..b', 'hoàng', 'có dấu']) {
    assert.ok(validateUsername(bad), bad);
  }
});

test('password length counts NFC code points, not UTF-16 units', () => {
  assert.equal(passwordLength('mụn'), 3);
  assert.equal(passwordLength('mụn'.normalize('NFD')), 3);
  assert.equal(passwordLength('😀'.repeat(15)), 15);
  assert.equal(validateNewPassword('😀'.repeat(15)), null);
  assert.match(validateNewPassword('x'.repeat(14)), /15/);
  assert.match(validateNewPassword('x'.repeat(129)), /128/);
  assert.equal(validateNewPassword('toi bi mun o tran'), null);
});

test('email is optional but must look like an address when given', () => {
  assert.equal(validateOptionalEmail(''), null);
  assert.equal(validateOptionalEmail('me@example.com'), null);
  assert.ok(validateOptionalEmail('khong-phai-email'));
});

test('recovery code accepts spaces or dashes but needs 20 characters', () => {
  assert.equal(validateRecoveryCode('7KQM-2XRD-9PWT-4HCA-JN3E'), null);
  assert.equal(validateRecoveryCode('7kqm 2xrd 9pwt 4hca jn3e'), null);
  assert.ok(validateRecoveryCode('7KQM-2XRD'));
});

test('recovery file and security notice are readable Vietnamese', () => {
  const text = recoveryCodeFileText('hoang', '7KQM-2XRD-9PWT-4HCA-JN3E', new Date('2026-12-15T03:00:00Z'));
  assert.match(text, /hoang/);
  assert.match(text, /7KQM-2XRD-9PWT-4HCA-JN3E/);
  assert.match(securityNoticeText('admin_reset|2026-12-15T03:00:00+00:00'), /quản trị viên/);
  assert.equal(securityNoticeText('la|x'), null);
  assert.equal(securityNoticeText(null), null);
});
