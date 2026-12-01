// Tests for lib/wizardDeepLink.ts — the Wizard thread's one-shot deep links
// leave the URL once the thread has acted on them, so a reload does not send
// the starter again (components/chat/WizardThread.tsx).
//
//     cd web && node --test lib/wizardDeepLink.test.mjs

import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  WIZARD_PROFILE_PARAMS,
  WIZARD_STARTER_PARAMS,
  withoutDeepLinkParams,
} from './wizardDeepLink.ts';

const ORIGIN = 'http://127.0.0.1:3000';

test('a sent starter leaves the URL', () => {
  assert.equal(
    withoutDeepLinkParams(`${ORIGIN}/?starter=Help%20me%20install%20a%20model`, WIZARD_STARTER_PARAMS),
    `${ORIGIN}/`,
  );
});

test('the open conversation stays: a reload of what is left only resumes the thread', () => {
  // The regression: the thread stamped `c` beside a starter that was still
  // there, so reloading `/?starter=…&c=<id>` sent the starter a second time.
  assert.equal(
    withoutDeepLinkParams(`${ORIGIN}/?starter=Check%20my%20services&c=conv-1`, WIZARD_STARTER_PARAMS),
    `${ORIGIN}/?c=conv-1`,
  );
  assert.equal(
    withoutDeepLinkParams(`${ORIGIN}/?c=conv-1&issue=ollama-down`, WIZARD_STARTER_PARAMS),
    `${ORIGIN}/?c=conv-1`,
  );
});

test('an issue link and a starter leave together', () => {
  assert.equal(
    withoutDeepLinkParams(`${ORIGIN}/?issue=no-gpu&starter=x&conversation=conv-2`, WIZARD_STARTER_PARAMS),
    `${ORIGIN}/?conversation=conv-2`,
  );
});

test('an applied profile pin leaves the URL and takes nothing else with it', () => {
  assert.equal(
    withoutDeepLinkParams(`${ORIGIN}/?profile=coder&starter=hello`, WIZARD_PROFILE_PARAMS),
    `${ORIGIN}/?starter=hello`,
  );
});

test('nothing to remove is null, so history is left alone', () => {
  assert.equal(withoutDeepLinkParams(`${ORIGIN}/?c=conv-1`, WIZARD_STARTER_PARAMS), null);
  assert.equal(withoutDeepLinkParams(`${ORIGIN}/`, WIZARD_PROFILE_PARAMS), null);
  assert.equal(withoutDeepLinkParams(`${ORIGIN}/?mode=council&prompt=hi`, [...WIZARD_STARTER_PARAMS, ...WIZARD_PROFILE_PARAMS]), null);
});

test('the path and the hash survive', () => {
  assert.equal(
    withoutDeepLinkParams(`${ORIGIN}/wizard?starter=x&c=1#latest`, WIZARD_STARTER_PARAMS),
    `${ORIGIN}/wizard?c=1#latest`,
  );
});

test('a string that is not a URL is left alone', () => {
  assert.equal(withoutDeepLinkParams('not a url', WIZARD_STARTER_PARAMS), null);
});

test('the one-shot lists never name the conversation parameters', () => {
  for (const name of [...WIZARD_STARTER_PARAMS, ...WIZARD_PROFILE_PARAMS]) {
    assert.notEqual(name, 'c');
    assert.notEqual(name, 'conversation');
  }
  assert.deepEqual([...WIZARD_STARTER_PARAMS], ['starter', 'issue']);
  assert.deepEqual([...WIZARD_PROFILE_PARAMS], ['profile']);
});
