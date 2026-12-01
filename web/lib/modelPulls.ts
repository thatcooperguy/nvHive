/**
 * Model installs on the Models page (app/models/page.tsx), the parts with no
 * React in them.
 *
 * An install is the page's own streaming request: `POST /v1/ollama/pull`
 * answers with progress events for as long as the browser keeps reading, and
 * the API relays Ollama's download inside that one request. There is no job
 * behind it (job-backed pulls are planned for 0.48), so what leaving does
 * depends on how you leave:
 *
 *   - moving to another nvHive page keeps the request open and the download
 *     running, but the progress bar is this page's state, so it is not there
 *     when you come back;
 *   - reloading or closing the tab ends the request; the API then drops its
 *     connection to Ollama, and Ollama stops the download.
 *
 * The page says so under the bar. The tab asks before the second case
 * happens for as long as a pull's request is open, whichever nvHive page is
 * showing by then: the request outlives the Models page, so the count of open
 * requests lives here and `pullModelStream` (lib/api.ts) reports the start
 * and the end of each one to it.
 *
 * Pure: no imports, no DOM. `node --test lib/modelPulls.test.mjs`.
 */

/** What the count of open pulls switches on and off. In the app that is the
 * tab's `beforeunload` listener. */
export interface PullGuard {
  arm: () => void;
  disarm: () => void;
}

/**
 * Keeps `guard` armed exactly while at least one pull request is open.
 *
 * `opened()` is called when a request starts and returns the function that
 * reports its end. A request ends in several ways (the pull completes, it
 * fails, Cancel aborts it, the connection closes) and more than one of them
 * may report it; only the first report counts, so the count never falls
 * below the requests that are really open.
 */
export function openPullCounter(guard: PullGuard): { opened: () => () => void } {
  let open = 0;
  return {
    opened() {
      if (open === 0) guard.arm();
      open += 1;
      let ended = false;
      return () => {
        if (ended) return;
        ended = true;
        open -= 1;
        if (open === 0) guard.disarm();
      };
    },
  };
}

/** The `beforeunload` listener the guard adds: the browser then asks before
 * a reload or a tab close. */
export function askBeforeUnload(event: { preventDefault: () => void; returnValue: unknown }): void {
  event.preventDefault();
  // Older Chrome and Edge show the prompt only when returnValue is set.
  event.returnValue = '';
}

/** What a row says when its request closed with neither a `complete` nor an
 * `error` event. Nothing is downloading any more, whatever the bar showed,
 * and the row's Cancel is what brings Install back. */
export const PULL_ENDED_EARLY_MESSAGE =
  'The download stopped before it finished. Press Cancel, then Install to try again.';

/** The line under a moving progress bar. */
export const PULL_STAYS_WITH_TAB_NOTE =
  'Keep this tab open until it finishes. Opening another nvHive page hides this bar but the download carries on; reloading or closing the tab stops it.';
