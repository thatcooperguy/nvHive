// Tests for lib/wizardThreadKey.ts — when the chat home remounts the Wizard
// thread (app/page.tsx) and, above all, when it must not.
//
//     cd web && node --test lib/wizardThreadKey.test.mjs

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { initialThreadKey, reduceThreadKey } from './wizardThreadKey.ts';

const run = (events, from = initialThreadKey) => events.reduce(reduceThreadKey, from);

test('the first message does not remount the thread: adopting the new conversation keeps the key', () => {
  // The regression in the 0.47.0 release commit: the thread creates its
  // conversation on the first message, the page followed the id into the key,
  // and the remount dropped the answer that was streaming.
  const after = reduceThreadKey(initialThreadKey, { type: 'adopt', id: 'conv-1' });
  assert.equal(after.key, initialThreadKey.key);
  assert.equal(after.shownId, 'conv-1');
});

test('opening the thread that is already shown is a no-op (no remount mid-stream)', () => {
  const adopted = run([{ type: 'adopt', id: 'conv-1' }]);
  assert.equal(reduceThreadKey(adopted, { type: 'open', id: 'conv-1' }), adopted);
  const opened = run([{ type: 'open', id: 'conv-2' }]);
  assert.equal(reduceThreadKey(opened, { type: 'open', id: 'conv-2' }), opened);
});

test('opening another thread remounts onto its id', () => {
  const after = run([{ type: 'adopt', id: 'conv-1' }, { type: 'open', id: 'conv-2' }]);
  assert.equal(after.key, 'conv-2');
  assert.equal(after.shownId, 'conv-2');
});

test('a fresh thread always gets a key nobody had before', () => {
  const seen = new Set([initialThreadKey.key]);
  let state = initialThreadKey;
  for (let i = 0; i < 5; i++) {
    state = reduceThreadKey(state, { type: 'fresh' });
    assert.equal(seen.has(state.key), false, `key ${state.key} repeats`);
    assert.equal(state.shownId, null);
    seen.add(state.key);
  }
});

test('New Chat after an adopted thread remounts, and that thread can be reopened', () => {
  const state = run([{ type: 'adopt', id: 'conv-1' }, { type: 'fresh' }]);
  assert.notEqual(state.key, initialThreadKey.key);
  assert.equal(state.shownId, null);
  const reopened = reduceThreadKey(state, { type: 'open', id: 'conv-1' });
  assert.equal(reopened.key, 'conv-1');
});

test('a second clean thread adopts its own conversation without a remount', () => {
  const fresh = run([{ type: 'adopt', id: 'conv-1' }, { type: 'fresh' }]);
  const adopted = reduceThreadKey(fresh, { type: 'adopt', id: 'conv-9' });
  assert.equal(adopted.key, fresh.key);
  assert.equal(adopted.shownId, 'conv-9');
});

test('adopting the id already shown returns the same state object', () => {
  const adopted = run([{ type: 'adopt', id: 'conv-1' }]);
  assert.equal(reduceThreadKey(adopted, { type: 'adopt', id: 'conv-1' }), adopted);
});
