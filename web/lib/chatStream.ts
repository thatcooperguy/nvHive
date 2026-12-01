// Pure rules for ending an answer that is still streaming: the Wizard
// thread's Stop button and Esc (components/chat/WizardThread.tsx) and the
// idle timeout of Ask and Convene (app/page.tsx). No DOM, no React, no
// `@/lib/api`; the components pass their rows in.

/** How long Ask and Convene wait in silence before they stop waiting. A
 * local model can spend minutes loading into memory before its first token,
 * and the API ends a silent Ollama stream itself after 180 s with a precise
 * error event (CHUNK_STALL_TIMEOUT in nvh/api/server.py), so the page waits
 * a little longer than that and lets the server's message win. */
export const STREAM_IDLE_TIMEOUT_MS = 200_000;

/** What the thread says when the idle timeout ends an answer. */
export const STREAM_IDLE_NOTE =
  'The answer stopped because nothing arrived for more than three minutes. Anything that did arrive is kept above. Send the message again to retry.';

/** The muted line under a Wizard answer the person stopped part-way. */
export const WIZARD_STOPPED_NOTE = 'Stopped. The answer above is as far as it got.';

/** The same line when Stop came before any of the answer had arrived. */
export const WIZARD_STOPPED_EMPTY_NOTE = 'Stopped before the answer started.';

/**
 * How long the idle timer should sleep before it looks again, in
 * milliseconds; 0 means the stream has been silent for the whole window and
 * the wait is over.
 *
 * The clock runs from the last token or event, never from the start of the
 * answer: an answer that is still arriving is never idle, however long it
 * takes. (The rule this replaces stopped every answer 60 s after it began.)
 * A clock that jumps backwards counts as no silence at all.
 */
export function idleWaitMs(
  lastActivityAt: number,
  now: number,
  timeoutMs: number = STREAM_IDLE_TIMEOUT_MS,
): number {
  const silentFor = Math.max(0, now - lastActivityAt);
  return Math.max(0, timeoutMs - silentFor);
}

/** The fields of a chat-page message the idle rule reads. */
export interface StreamRow {
  role: string;
  content: string;
  streaming?: boolean;
}

/**
 * The thread after the idle timeout ended its last answer: the text that
 * arrived stays (no longer marked as streaming) and `note` follows it. When
 * nothing had arrived the note takes the place of the empty bubble.
 */
export function withIdleStop<M extends StreamRow>(messages: readonly M[], note: M): M[] {
  const last = messages[messages.length - 1];
  if (!last || last.role !== 'assistant' || !last.streaming) return [...messages, note];
  const earlier = messages.slice(0, -1);
  if (last.content.trim() === '') return [...earlier, note];
  return [...earlier, { ...last, streaming: false }, note];
}

/** The fields of a Wizard message the Stop rule reads. */
export interface StoppableRow {
  id: string;
  role: string;
  content: string;
  /** Tools the server ran for this turn: a bubble that lists them is not empty. */
  serverToolTrace?: readonly unknown[];
  /** Cards this turn surfaced: the same. */
  toolCalls?: readonly unknown[];
}

/**
 * The Wizard thread after the person stopped the answer `assistantId` was
 * receiving. What had streamed stays in its bubble and a note (built by
 * `makeNote` from the wording above) goes directly under it; a bubble with
 * nothing to show is dropped and the note stands in for it. An id that is no
 * longer in the thread (it was cleared meanwhile) changes nothing.
 */
export function withStoppedTurn<M extends StoppableRow>(
  messages: readonly M[],
  assistantId: string,
  makeNote: (text: string) => M,
): M[] {
  const index = messages.findIndex(m => m.id === assistantId);
  if (index < 0) return [...messages];
  const turn = messages[index];
  const shows =
    turn.content.trim() !== ''
    || (turn.serverToolTrace?.length ?? 0) > 0
    || (turn.toolCalls?.length ?? 0) > 0;
  const before = messages.slice(0, index);
  const after = messages.slice(index + 1);
  return shows
    ? [...before, turn, makeNote(WIZARD_STOPPED_NOTE), ...after]
    : [...before, makeNote(WIZARD_STOPPED_EMPTY_NOTE), ...after];
}

/**
 * A stored assistant turn that was stopped (its wizard-meta tail says
 * `stopped: true`; the server keeps the question and what had streamed), as
 * the rows the live thread showed for it: the partial answer with the note
 * under it, or the note alone when the server stored only its placeholder
 * line (the same words as WIZARD_STOPPED_EMPTY_NOTE) because nothing had
 * streamed. A turn that was not stopped comes back unchanged.
 */
export function reloadedStoppedTurn<M extends StoppableRow>(
  turn: M,
  stopped: boolean,
  makeNote: (text: string) => M,
): M[] {
  if (!stopped) return [turn];
  const text = turn.content.trim();
  if (text === '' || text === WIZARD_STOPPED_EMPTY_NOTE) return [makeNote(WIZARD_STOPPED_EMPTY_NOTE)];
  return [turn, makeNote(WIZARD_STOPPED_NOTE)];
}

/**
 * True when a failed stream read is the page's own doing — Stop, a re-send,
 * leaving the thread — and so never an error to show. The signal is asked
 * first: an aborted fetch does not always surface as an `AbortError` (the
 * stream helper reports "API is offline" when every base it tried was
 * aborted before it answered).
 */
export function isStreamAbort(err: unknown, signal?: { aborted: boolean } | null): boolean {
  if (signal?.aborted) return true;
  return typeof err === 'object' && err !== null && (err as { name?: unknown }).name === 'AbortError';
}

/**
 * Where the mascot rests once a streaming Wizard turn was aborted. The
 * stream's own events are all that move it out of thinking / working, and an
 * aborted stream sends no more of them, so every abort settles it: back to
 * `asking` when the person pressed Stop and cards of this turn still wait for
 * a click, otherwise `idle`. An abort nobody pressed Stop for (leaving the
 * thread, opening another one) is always `idle`: its cards went with it.
 */
export function mascotStateAfterAbort(stopped: boolean, cardsWaiting: number): 'asking' | 'idle' {
  return stopped && cardsWaiting > 0 ? 'asking' : 'idle';
}

/**
 * How long the thread waits after an aborted turn before it asks the sidebar
 * to refresh. The server stores a turn the client ended from a task of its
 * own, once the connection has dropped (`_persist_stopped_turn` in
 * nvh/integrations/wizard/chat.py), so a refresh sent at once would read the
 * row before that write: still untitled, still 0 messages.
 */
export const STOPPED_TURN_REFRESH_DELAY_MS = 500;

/**
 * True for the click the browser counts as the second of a double-click
 * (`MouseEvent.detail`; the press that begins the click carries the same
 * count). Stop takes Send's place under the pointer the moment a turn
 * starts, and Send takes it back the moment a stop settles, so the second
 * click of a double-click on either lands on the other: it would end the
 * turn the first click began, or send the draft typed while it streamed.
 * A single click counts 1 and a keyboard activation 0: both are meant. So
 * is a third click and any after it: the count keeps climbing for as long
 * as the clicks follow each other inside the double-click interval, and
 * someone clicking Stop again and again must not be ignored each time.
 */
export function isRepeatClick(detail: number): boolean {
  return detail === 2;
}

/**
 * True for every click that continues a multi-click begun elsewhere: Send's
 * rule, stricter than Stop's. Send comes back under the pointer when a stop
 * settles, so the second, third and later clicks of someone clicking Stop
 * again and again all land on it, and each would send the draft typed while
 * the answer streamed. Dropping them costs a pause before a deliberate
 * Stop-then-Send on the same spot; the draft stays in the box. Stop cannot
 * use this rule: it would be dead for as long as the clicks kept coming.
 */
export function isCarriedClick(detail: number): boolean {
  return detail > 1;
}

/** A dialog that is open: the debug report, the command palette and the
 * shortcut list are mounted only while open and mark themselves this way. */
export const OPEN_DIALOG_SELECTOR = '[role="dialog"][aria-modal="true"]';

/** A field Esc already means something in: the sidebar's rename box
 * (cancel) and its search box (clear). */
export const ESC_FIELD_SELECTOR = 'input, textarea, select';

/** The one question the Esc rule asks of `document`. */
export interface EscPage {
  querySelector(selector: string): unknown;
}

/**
 * True when an Esc pressed while a Wizard answer streams was meant for
 * something else on the page, and so must not stop the answer: a dialog is
 * open (Esc closes it), or the key was typed in a field other than the
 * Wizard's own composer (Esc is that field's). None of those handlers marks
 * the event, so the page is asked instead. `target` is the key event's
 * target and `composer` the composer's element; Esc typed there, on a button
 * or on the page itself still stops the answer.
 */
export function escBelongsElsewhere(target: unknown, composer: unknown, page: EscPage): boolean {
  if (page.querySelector(OPEN_DIALOG_SELECTOR)) return true;
  if (!target || target === composer) return false;
  const closest = (target as { closest?: unknown }).closest;
  return typeof closest === 'function' && Boolean(closest.call(target, ESC_FIELD_SELECTOR));
}
