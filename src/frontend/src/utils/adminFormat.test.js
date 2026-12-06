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
