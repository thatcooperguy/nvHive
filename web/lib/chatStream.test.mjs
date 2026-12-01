// Tests for lib/chatStream.ts — when a streaming answer is ended and what the
// thread keeps: the idle timeout of Ask and Convene (app/page.tsx) and the
// Wizard thread's Stop (components/chat/WizardThread.tsx).
//
//     cd web && node --test lib/chatStream.test.mjs

import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  ESC_FIELD_SELECTOR,
  OPEN_DIALOG_SELECTOR,
  STOPPED_TURN_REFRESH_DELAY_MS,
  STREAM_IDLE_NOTE,
  STREAM_IDLE_TIMEOUT_MS,
  WIZARD_STOPPED_EMPTY_NOTE,
  WIZARD_STOPPED_NOTE,
  escBelongsElsewhere,
  idleWaitMs,
  isCarriedClick,
  isRepeatClick,
  isStreamAbort,
  mascotStateAfterAbort,
  withIdleStop,
  reloadedStoppedTurn,
  withStoppedTurn,
} from './chatStream.ts';

// ── idle timeout ────────────────────────────────────────────────────────────

test('the idle window outlasts the stall limit of the API and the note says how long', () => {
  // The API ends a silent Ollama stream itself after 180 s with a precise error
  // event (CHUNK_STALL_TIMEOUT in nvh/api/server.py); the page must not give up
  // first, or a cold local model that takes three minutes to load loses that message.
  assert.equal(STREAM_IDLE_TIMEOUT_MS, 200_000);
  assert.ok(STREAM_IDLE_TIMEOUT_MS > 180_000);
  assert.match(STREAM_IDLE_NOTE, /nothing arrived for more than three minutes/);
});

test('an answer that is still arriving is never idle, however long it has run', () => {
  // The regression: every answer was stopped 60 s after it began. Ten minutes
  // in, with a token one second ago, the timer has the window minus that second left.
  const started = 1_000_000;
  const now = started + 10 * 60_000;
  assert.equal(idleWaitMs(now - 1_000, now), STREAM_IDLE_TIMEOUT_MS - 1_000);
});

test('a stream that just opened sleeps the whole window', () => {
  assert.equal(idleWaitMs(5_000, 5_000), STREAM_IDLE_TIMEOUT_MS);
});

test('90 s of silence is not idle yet: a local model may still be loading', () => {
  assert.equal(idleWaitMs(0, 90_000), STREAM_IDLE_TIMEOUT_MS - 90_000);
});

test('the full window of silence ends the wait, and so does anything longer', () => {
  assert.equal(idleWaitMs(0, STREAM_IDLE_TIMEOUT_MS), 0);
  assert.equal(idleWaitMs(0, 500_000), 0);
});

test('a clock that jumps backwards counts as no silence', () => {
  assert.equal(idleWaitMs(10_000, 4_000), STREAM_IDLE_TIMEOUT_MS);
});

test('the window can be passed in', () => {
  assert.equal(idleWaitMs(0, 400, 1_000), 600);
  assert.equal(idleWaitMs(0, 1_000, 1_000), 0);
});

const note = { id: 'note', role: 'error', content: STREAM_IDLE_NOTE };

test('idle stop keeps the partial text, clears its streaming mark and adds the note after it', () => {
  const thread = [
    { id: 'u', role: 'user', content: 'why is the sky blue?' },
    { id: 'a', role: 'assistant', content: 'Because of Rayleigh', streaming: true },
  ];
  const after = withIdleStop(thread, note);
  assert.deepEqual(after, [
    thread[0],
    { id: 'a', role: 'assistant', content: 'Because of Rayleigh', streaming: false },
    note,
  ]);
  // The input list and its rows are left as they were.
  assert.equal(thread.length, 2);
  assert.equal(thread[1].streaming, true);
});

test('idle stop with nothing received puts the note where the empty bubble was', () => {
  const thread = [
    { id: 'u', role: 'user', content: 'hello' },
    { id: 'a', role: 'assistant', content: '  ', streaming: true },
  ];
  assert.deepEqual(withIdleStop(thread, note), [thread[0], note]);
});

test('idle stop never rewrites a finished answer or a user turn', () => {
  const done = [
    { id: 'u', role: 'user', content: 'hello' },
    { id: 'a', role: 'assistant', content: '', streaming: false },
  ];
  assert.deepEqual(withIdleStop(done, note), [...done, note]);
  const userLast = [{ id: 'u', role: 'user', content: 'hello' }];
  assert.deepEqual(withIdleStop(userLast, note), [...userLast, note]);
  assert.deepEqual(withIdleStop([], note), [note]);
});

// ── Wizard Stop ─────────────────────────────────────────────────────────────

const system = text => ({ id: `note:${text}`, role: 'system', content: text });

test('Stop keeps what streamed and puts a plain line directly under it', () => {
  const thread = [
    { id: 'u', role: 'user', content: 'check my services' },
    { id: 'a', role: 'assistant', content: 'Ollama is up and' },
  ];
  const after = withStoppedTurn(thread, 'a', system);
  assert.deepEqual(after, [thread[0], thread[1], system(WIZARD_STOPPED_NOTE)]);
  assert.equal(after[1], thread[1], 'the partial answer is the same row, untouched');
  assert.equal(WIZARD_STOPPED_NOTE.startsWith('Stopped.'), true);
});

test('Stop before any text drops the empty bubble and says so', () => {
  const thread = [
    { id: 'u', role: 'user', content: 'check my services' },
    { id: 'a', role: 'assistant', content: '', toolCalls: [], serverToolTrace: [] },
  ];
  assert.deepEqual(withStoppedTurn(thread, 'a', system), [thread[0], system(WIZARD_STOPPED_EMPTY_NOTE)]);
});

test('a bubble that only lists the tools that ran is kept', () => {
  const thread = [
    { id: 'u', role: 'user', content: 'check my services' },
    { id: 'a', role: 'assistant', content: '', serverToolTrace: [{ name: 'service_status' }] },
  ];
  assert.deepEqual(withStoppedTurn(thread, 'a', system), [...thread, system(WIZARD_STOPPED_NOTE)]);
  const cards = [{ id: 'a', role: 'assistant', content: '', toolCalls: [{ name: 'repair_workspace' }] }];
  assert.deepEqual(withStoppedTurn(cards, 'a', system), [...cards, system(WIZARD_STOPPED_NOTE)]);
});

test('the line sits under the stopped turn even when a later row was added meanwhile', () => {
  const thread = [
    { id: 'u', role: 'user', content: 'q' },
    { id: 'a', role: 'assistant', content: 'partial' },
    { id: 's', role: 'system', content: 'refresh_models finished' },
  ];
  const after = withStoppedTurn(thread, 'a', system);
  assert.deepEqual(after.map(m => m.id), ['u', 'a', `note:${WIZARD_STOPPED_NOTE}`, 's']);
});

test('a turn that is no longer in the thread changes nothing', () => {
  const thread = [{ id: 'u', role: 'user', content: 'q' }];
  assert.deepEqual(withStoppedTurn(thread, 'gone', system), thread);
  assert.deepEqual(withStoppedTurn([], 'gone', system), []);
});

// ── an abort is never an error ──────────────────────────────────────────────

test('an AbortError is an abort, with or without a signal to ask', () => {
  const err = new Error('The operation was aborted.');
  err.name = 'AbortError';
  assert.equal(isStreamAbort(err), true);
  assert.equal(isStreamAbort(err, { aborted: false }), true);
});

test('whatever the read failed with, an aborted signal makes it an abort', () => {
  // The stream helper reports this when every base was aborted before answering.
  assert.equal(isStreamAbort(new Error('Hive API is offline. Tried http://127.0.0.1:8000'), { aborted: true }), true);
  assert.equal(isStreamAbort(new TypeError('network error'), { aborted: true }), true);
  assert.equal(isStreamAbort('stopped', { aborted: true }), true);
  assert.equal(isStreamAbort(undefined, { aborted: true }), true);
});

test('a real failure on a live stream is still an error', () => {
  assert.equal(isStreamAbort(new Error('HTTP 500'), { aborted: false }), false);
  assert.equal(isStreamAbort(new Error('HTTP 500')), false);
  assert.equal(isStreamAbort(new TypeError('Failed to fetch'), null), false);
  assert.equal(isStreamAbort(null), false);
  assert.equal(isStreamAbort('AbortError'), false);
});

// ── a stopped turn after a reload ───────────────────────────────────────────

const reloadNote = text => ({ id: 'note', role: 'system', content: text });

test('a stored stopped turn reloads as the partial answer with the line under it', () => {
  const turn = { id: 'a1', role: 'assistant', content: 'Your GPU can run' };
  assert.deepEqual(reloadedStoppedTurn(turn, true, reloadNote), [turn, reloadNote(WIZARD_STOPPED_NOTE)]);
});

test('a turn stopped before any text reloads as the line alone, not as an answer bubble', () => {
  // The server stores the same sentence as the placeholder text of such a turn.
  const placeholder = { id: 'a1', role: 'assistant', content: WIZARD_STOPPED_EMPTY_NOTE };
  assert.deepEqual(reloadedStoppedTurn(placeholder, true, reloadNote), [reloadNote(WIZARD_STOPPED_EMPTY_NOTE)]);
  const blank = { id: 'a2', role: 'assistant', content: '  ' };
  assert.deepEqual(reloadedStoppedTurn(blank, true, reloadNote), [reloadNote(WIZARD_STOPPED_EMPTY_NOTE)]);
});

test('a turn that was not stopped reloads unchanged', () => {
  const turn = { id: 'a1', role: 'assistant', content: 'Done.' };
  assert.deepEqual(reloadedStoppedTurn(turn, false, reloadNote), [turn]);
});

// ── after an abort: the mascot and the sidebar ──────────────────────────────

test('an abort nobody pressed Stop for still settles the mascot to idle', () => {
  // The regression: leaving a thread that was streaming published nothing, and
  // the sprite stayed in its looping thinking state on every page.
  assert.equal(mascotStateAfterAbort(false, 0), 'idle');
  // The cards of a thread that was left went with it: nothing is asking.
  assert.equal(mascotStateAfterAbort(false, 2), 'idle');
});

test('Stop goes back to asking while cards of the turn wait, otherwise to idle', () => {
  assert.equal(mascotStateAfterAbort(true, 1), 'asking');
  assert.equal(mascotStateAfterAbort(true, 3), 'asking');
  assert.equal(mascotStateAfterAbort(true, 0), 'idle');
});

test('the sidebar refresh after an abort waits for the server to store the turn', () => {
  // The server writes a stopped turn from a task of its own once the
  // connection has dropped; a refresh sent at once reads the row too early.
  assert.equal(STOPPED_TURN_REFRESH_DELAY_MS, 500);
  assert.ok(STOPPED_TURN_REFRESH_DELAY_MS > 0);
});

// ── Stop is not Send's second click ─────────────────────────────────────────

test('the second click of a double-click is a repeat; a single click and the keyboard are not', () => {
  // `MouseEvent.detail`: 0 for Enter or Space on the button, 1 for one click,
  // 2 and up for the later clicks of a multi-click.
  assert.equal(isRepeatClick(0), false);
  assert.equal(isRepeatClick(1), false);
  assert.equal(isRepeatClick(2), true);
});

test('a third click and any after it are meant: clicking Stop again and again must work', () => {
  // The count keeps climbing while each click follows the last inside the
  // double-click interval. Dropping every one of them left Stop dead until
  // the user paused for longer than that interval.
  for (const detail of [3, 4, 5, 12]) assert.equal(isRepeatClick(detail), false, String(detail));
});

test('Send drops every click carried over from Stop; a single click and the keyboard send', () => {
  // Clicking Stop three or four times: click 1 stops, Send takes its place,
  // and clicks 2, 3, 4 land on Send. None of them may send the draft.
  assert.equal(isCarriedClick(0), false);
  assert.equal(isCarriedClick(1), false);
  for (const detail of [2, 3, 4, 9]) assert.equal(isCarriedClick(detail), true, String(detail));
});

// ── Esc while an answer streams ─────────────────────────────────────────────

/** A stand-in for a DOM node: `closest` finds it when the selector lists its tag. */
const element = tag => ({
  tag,
  closest(selector) {
    return selector.split(',').map(part => part.trim()).includes(this.tag) ? this : null;
  },
});
/** A stand-in for `document`, with or without an open dialog in it. */
const page = dialogOpen => ({
  querySelector: selector => (dialogOpen && selector === OPEN_DIALOG_SELECTOR ? element('div') : null),
});
const composer = element('textarea');

test('Esc in the composer, on a button or on the page itself stops the answer', () => {
  assert.equal(escBelongsElsewhere(composer, composer, page(false)), false);
  assert.equal(escBelongsElsewhere(element('button'), composer, page(false)), false);
  assert.equal(escBelongsElsewhere(element('body'), composer, page(false)), false);
  // A key event can also target the document, which has no `closest`.
  assert.equal(escBelongsElsewhere({}, composer, page(false)), false);
  assert.equal(escBelongsElsewhere(null, composer, page(false)), false);
});

test('Esc typed in another field belongs to that field', () => {
  // The sidebar's rename box cancels on Esc and its search box clears; before
  // this rule either one also stopped the answer that was streaming.
  assert.equal(escBelongsElsewhere(element('input'), composer, page(false)), true);
  assert.equal(escBelongsElsewhere(element('select'), composer, page(false)), true);
  // Another textarea is not the composer, even though the composer is one.
  assert.equal(escBelongsElsewhere(element('textarea'), composer, page(false)), true);
  assert.equal(ESC_FIELD_SELECTOR, 'input, textarea, select');
});

test('Esc while a dialog is open closes the dialog, wherever the focus is', () => {
  // The debug report closes on Esc from a window listener and marks nothing.
  assert.equal(escBelongsElsewhere(composer, composer, page(true)), true);
  assert.equal(escBelongsElsewhere(element('body'), composer, page(true)), true);
  assert.equal(escBelongsElsewhere(null, composer, page(true)), true);
  assert.equal(OPEN_DIALOG_SELECTOR, '[role="dialog"][aria-modal="true"]');
});
