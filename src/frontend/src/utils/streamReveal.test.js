import assert from 'node:assert/strict';
import test from 'node:test';

import { CATCH_UP_FRAMES, nextRevealLength } from './streamReveal.js';

test('a large chunk is revealed over several frames instead of all at once', () => {
  const chunk = 'x'.repeat(96);
  let shown = 0;
  const steps = [];
  while (shown < chunk.length) {
    shown = nextRevealLength(shown, chunk);
    steps.push(shown);
  }
  assert.ok(steps[0] < chunk.length / 2, 'first frame shows only part of the chunk');
  assert.ok(steps.length >= CATCH_UP_FRAMES && steps.length <= 40, `frames: ${steps.length}`);
  assert.equal(steps.at(-1), chunk.length);
});

test('reveal speeds up with the backlog and never stalls on short tails', () => {
  assert.ok(nextRevealLength(0, 'y'.repeat(600)) - 0 >= 100);
  assert.equal(nextRevealLength(0, 'ab'), 2);
  assert.equal(nextRevealLength(5, 'abcde'), 5);
});

test('emoji surrogate pairs are never split', () => {
  const text = `a${'😀'}b`;
  for (let shown = 0; shown < text.length; ) {
    shown = nextRevealLength(shown, text);
    const code = text.charCodeAt(shown - 1);
    assert.ok(!(code >= 0xd800 && code <= 0xdbff), `cut inside surrogate at ${shown}`);
  }
});
