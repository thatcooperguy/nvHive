// Tests for lib/modelPulls.ts — when the tab asks before a reload stops a
// model install (lib/api.ts pullModelStream reports each request's start and
// end to the counter), and what the row says about a request that ended early.
//
//     cd web && node --test lib/modelPulls.test.mjs

import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  PULL_ENDED_EARLY_MESSAGE,
  PULL_STAYS_WITH_TAB_NOTE,
  askBeforeUnload,
  openPullCounter,
} from './modelPulls.ts';

/** A guard that writes down what the counter did to it. */
function recordingGuard() {
  const calls = [];
  return { calls, arm: () => calls.push('arm'), disarm: () => calls.push('disarm') };
}

test('with no pull open there is nothing a reload could stop', () => {
  const guard = recordingGuard();
  openPullCounter(guard);
  assert.deepEqual(guard.calls, []);
});

test('the guard is on from the moment a pull opens until it ends', () => {
  const guard = recordingGuard();
  const pulls = openPullCounter(guard);
  const ended = pulls.opened();
  assert.deepEqual(guard.calls, ['arm']);
  ended();
  assert.deepEqual(guard.calls, ['arm', 'disarm']);
});

test('with several pulls open the guard stays on until the last one ends', () => {
  const guard = recordingGuard();
  const pulls = openPullCounter(guard);
  const firstEnded = pulls.opened();
  const secondEnded = pulls.opened();
  // One listener for the tab, however many downloads it carries.
  assert.deepEqual(guard.calls, ['arm']);
  firstEnded();
  assert.deepEqual(guard.calls, ['arm']);
  secondEnded();
  assert.deepEqual(guard.calls, ['arm', 'disarm']);
});

test('a pull that reports its end twice is counted once', () => {
  // An error event followed by the connection closing, say. A second report
  // must not take the guard away from a download that is still running.
  const guard = recordingGuard();
  const pulls = openPullCounter(guard);
  const failedEnded = pulls.opened();
  const runningEnded = pulls.opened();
  failedEnded();
  failedEnded();
  assert.deepEqual(guard.calls, ['arm']);
  runningEnded();
  assert.deepEqual(guard.calls, ['arm', 'disarm']);
});

test('a pull started after the last one ended turns the guard on again', () => {
  const guard = recordingGuard();
  const pulls = openPullCounter(guard);
  pulls.opened()();
  const ended = pulls.opened();
  assert.deepEqual(guard.calls, ['arm', 'disarm', 'arm']);
  ended();
  assert.deepEqual(guard.calls, ['arm', 'disarm', 'arm', 'disarm']);
});

test('the unload listener makes the browser ask', () => {
  let prevented = 0;
  const event = { preventDefault: () => { prevented += 1; }, returnValue: undefined };
  askBeforeUnload(event);
  assert.equal(prevented, 1);
  // Older Chrome and Edge read returnValue, not preventDefault.
  assert.equal(event.returnValue, '');
});

test('a request that closed early says so and names the way back to Install', () => {
  assert.match(PULL_ENDED_EARLY_MESSAGE, /stopped before it finished/);
  assert.match(PULL_ENDED_EARLY_MESSAGE, /Press Cancel, then Install/);
});

test('the note says what each way of leaving does', () => {
  assert.match(PULL_STAYS_WITH_TAB_NOTE, /Keep this tab open/);
  assert.match(PULL_STAYS_WITH_TAB_NOTE, /another nvHive page hides this bar but the download carries on/);
  assert.match(PULL_STAYS_WITH_TAB_NOTE, /reloading or closing the tab stops it/);
});
