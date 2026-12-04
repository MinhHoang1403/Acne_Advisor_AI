import assert from 'node:assert/strict';
import test from 'node:test';

import { googleLoginUrl, loginErrorMessage } from './authApi.js';
import { CSRF_HEADER, withAuthOptions } from './chatApi.js';

test('state-changing requests carry the CSRF header and same-origin cookies', () => {
  for (const method of ['POST', 'PATCH', 'DELETE', 'put']) {
    const options = withAuthOptions({ method, headers: { 'Content-Type': 'application/json' } });
    assert.equal(options.headers.get(CSRF_HEADER), '1');
    assert.equal(options.headers.get('Content-Type'), 'application/json');
    assert.equal(options.credentials, 'same-origin');
  }
});

test('safe requests do not need the CSRF header', () => {
  const options = withAuthOptions({});
  assert.equal(options.method, 'GET');
  assert.equal(options.headers.get(CSRF_HEADER), null);
  assert.equal(options.credentials, 'same-origin');
});

test('google login URL only carries the open guest chat id', () => {
  assert.match(googleLoginUrl(), /\/auth\/google\/login$/);
  assert.match(googleLoginUrl('abc-123'), /\/auth\/google\/login\?claim_session=abc-123$/);
});

test('login error codes map to Vietnamese messages without echoing raw input', () => {
  assert.equal(loginErrorMessage(null), null);
  assert.match(loginErrorMessage('invalid_state'), /hết hạn hoặc không hợp lệ/);
  assert.equal(loginErrorMessage('<script>'), 'Đăng nhập không thành công. Vui lòng thử lại.');
});
