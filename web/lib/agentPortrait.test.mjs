// Tests for lib/agentPortrait.ts — why Generate Portrait came back empty, in
// the server's own words, and the auth headers the modal's direct call sends
// (components/CreateAgentModal.tsx).
//
//     cd web && node --test lib/agentPortrait.test.mjs

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { portraitRefusal } from './agentPortrait.ts';

const FALLBACK = 'Image generation isn’t configured (no NVIDIA API key, no local ComfyUI). Upload an image instead.';
const options = { name: 'my-helper', fallback: FALLBACK };

// What nvh/api/server.py sends when neither backend exists.
const NO_BACKEND_ERROR =
  'Image generation failed (none): No portrait generator available. Either:\n' +
  '  • set NVAPI_KEY to use NVIDIA-hosted image gen,\n' +
  '  • start ComfyUI locally and re-try,\n' +
  '  • upload an image via POST /v1/wizard/profiles/{name}/avatar/upload,\n' +
  '  • or drop a PNG/JPG at $NVH_HOME/agent-profiles/avatars/<name>.<ext>.';
const NO_BACKEND_PLAN = 'no image backend · set NVAPI_KEY or start ComfyUI (Setup → ComfyUI)';

// [what happened, the reply, the kind, the whole message]
const CASES = [
  [
    'the profile is not on disk',
    { status: 404, detail: "Profile 'my-helper' not found" },
    'profile_missing',
    'The API has no saved agent called "my-helper" to draw a portrait for (HTTP 404: Profile \'my-helper\' not found). ' +
      'Press Generate Portrait again: it saves the agent before it draws.',
  ],
  [
    'the API key is missing',
    { status: 401, detail: 'Invalid or missing API key.' },
    'unauthorized',
    "The API did not accept this page's API key (HTTP 401: Invalid or missing API key.), so no portrait was drawn.",
  ],
  [
    'the key is not allowed',
    { status: 403 },
    'unauthorized',
    "The API did not accept this page's API key (HTTP 403), so no portrait was drawn.",
  ],
  [
    'no image backend, with the planner line',
    { status: 200, error: NO_BACKEND_ERROR, backend: null, plan: NO_BACKEND_PLAN },
    'no_backend',
    'No image generator is set up on this machine, so no portrait was drawn. ' +
      `The API says: ${NO_BACKEND_PLAN}. ` +
      'Upload an image instead, or set one up and press Generate Portrait again.',
  ],
  [
    'no image backend, planner unavailable',
    { status: 200, error: NO_BACKEND_ERROR, backend: null, plan: '' },
    'no_backend',
    'No image generator is set up on this machine, so no portrait was drawn. ' +
      'The API says: Image generation failed (none): No portrait generator available. Either: ' +
      'set NVAPI_KEY to use NVIDIA-hosted image gen, start ComfyUI locally and re-try, ' +
      'upload an image via POST /v1/wizard/profiles/{name}/avatar/upload, ' +
      'or drop a PNG/JPG at $NVH_HOME/agent-profiles/avatars/<name>.<ext>. ' +
      'Upload an image instead, or set one up and press Generate Portrait again.',
  ],
  [
    'the hosted backend failed',
    {
      status: 200,
      error: 'Image generation failed (nvidia): HTTP 402 from the image endpoint',
      backend: 'nvidia',
      plan: 'NVIDIA-hosted · cost unknown',
    },
    'failed',
    'Image generation failed (nvidia): HTTP 402 from the image endpoint. Plan: NVIDIA-hosted · cost unknown',
  ],
  [
    'ComfyUI failed and the error does not name it',
    { status: 200, error: 'workflow rejected: missing checkpoint', backend: 'comfyui', plan: '' },
    'failed',
    'workflow rejected: missing checkpoint. Backend: comfyui.',
  ],
  [
    'the build has no image helper',
    {
      status: 200,
      error: "ComfyUI portrait generation isn't wired up in this build.",
      hint: 'Install the ComfyUI studio pack and retry, or upload a PNG to NVH_HOME/agent-profiles/avatars/<name>.png manually.',
    },
    'failed',
    "ComfyUI portrait generation isn't wired up in this build. " +
      'Install the ComfyUI studio pack and retry, or upload a PNG to NVH_HOME/agent-profiles/avatars/<name>.png manually.',
  ],
  [
    'an answer with no reason at all',
    { status: 200 },
    'no_backend',
    FALLBACK,
  ],
  [
    'a validation error',
    { status: 422, detail: [{ loc: ['body', 'prompt'], msg: 'String should have at most 2000 characters' }] },
    'failed',
    'The API could not draw the portrait (HTTP 422: String should have at most 2000 characters).',
  ],
  [
    'a server error with no body',
    { status: 500 },
    'failed',
    'The API could not draw the portrait (HTTP 500).',
  ],
];

for (const [what, reply, kind, message] of CASES) {
  test(`when ${what}, the modal says so`, () => {
    assert.deepEqual(portraitRefusal(reply, options), { kind, message });
  });
}

test('the four refusals read differently, where one fixed sentence used to cover them all', () => {
  const messages = new Set(
    [CASES[0], CASES[1], CASES[3], CASES[5]].map(([, reply]) => portraitRefusal(reply, options).message),
  );
  assert.equal(messages.size, 4);
  for (const message of messages) assert.notEqual(message, FALLBACK);
});

test('a "none" backend is no backend', () => {
  const refusal = portraitRefusal({ status: 200, error: NO_BACKEND_ERROR, backend: 'none', plan: NO_BACKEND_PLAN }, options);
  assert.equal(refusal.kind, 'no_backend');
});
