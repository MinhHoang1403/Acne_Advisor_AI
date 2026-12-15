import test from 'node:test';
import assert from 'node:assert/strict';
import {
  canChangeRole,
  canDeleteUser,
  deleteBlockedReason,
  documentTypeLabel,
  formatBytes,
  isSupportedDocument,
  jobStepIndex,
  titleFromFilename,
} from './adminFormat.js';

const owner = { id: 'o', role: 'owner' };
const admin = { id: 'a', role: 'admin' };
const user = { id: 'u', role: 'user' };

test('only the owner changes roles and never the owner itself', () => {
  assert.equal(canChangeRole(owner, admin), true);
  assert.equal(canChangeRole(owner, user), true);
  assert.equal(canChangeRole(owner, owner), false);
  assert.equal(canChangeRole(admin, user), false);
  assert.equal(canChangeRole(admin, owner), false);
});

test('admins delete only normal accounts and never themselves', () => {
  assert.equal(canDeleteUser(owner, user), true);
  assert.equal(canDeleteUser(admin, user), true);
  assert.equal(canDeleteUser(admin, admin), false);
  assert.equal(canDeleteUser(owner, admin), false);
  assert.equal(canDeleteUser(admin, owner), false);
  assert.equal(canDeleteUser(user, user), false);
  assert.match(deleteBlockedReason(owner, admin), /gỡ quyền/);
  assert.match(deleteBlockedReason(admin, owner), /admin chính/);
});

test('document helpers', () => {
  assert.equal(formatBytes(512), '512 B');
  assert.equal(formatBytes(2048), '2.0 KB');
  assert.equal(formatBytes(3 * 1024 * 1024), '3.0 MB');
  assert.equal(documentTypeLabel('Huong-dan.DOCX'), 'DOCX');
  assert.equal(isSupportedDocument('a.pdf', ['.pdf']), true);
  assert.equal(isSupportedDocument('a.exe', ['.pdf']), false);
  assert.equal(titleFromFilename('huong_dan-tri-mun.pdf'), 'huong dan tri mun');
  assert.equal(jobStepIndex({ stage: 'building' }), 2);
  assert.equal(jobStepIndex({ stage: 'queued' }), -1);
});

test('local accounts: never promoted, reset codes follow the admin hierarchy', async () => {
  const { accountIdentifier, accountSearchText, canChangeRole, canIssueResetCode } = await import('./adminFormat.js');
  const owner = { id: 'o', role: 'owner', auth_provider: 'google' };
  const helper = { id: 'h', role: 'admin', auth_provider: 'google' };
  const local = { id: 'l', role: 'user', auth_provider: 'local', username: 'hoang', email: null, display_name: 'Hoàng' };
  const google = { id: 'g', role: 'user', auth_provider: 'google', email: 'g@example.com', display_name: 'G' };

  assert.equal(canChangeRole(owner, local), false);
  assert.equal(canChangeRole(owner, google), true);
  assert.equal(canIssueResetCode(owner, local), true);
  assert.equal(canIssueResetCode(helper, local), true);
  assert.equal(canIssueResetCode(owner, google), false);
  assert.equal(canIssueResetCode({ ...local, role: 'user' }, local), false);
  assert.equal(accountIdentifier(local), '@hoang');
  assert.equal(accountIdentifier({ ...local, email: 'h@example.com' }), '@hoang · h@example.com');
  assert.equal(accountIdentifier(google), 'g@example.com');
  assert.match(accountSearchText(local), /hoang/);
});
