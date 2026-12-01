// The Wizard thread's one-shot deep links (components/chat/WizardThread.tsx):
//
//   /?starter=<text>   send this as the first message (Setup's "ask the Wizard")
//   /?issue=<id>       the same, worded from the diagnostics finding
//   /?profile=<name>   pin an agent profile (the /agents cards)
//
// Each one tells the thread to do something once. Left in the address bar it
// is done again by a reload or a remount — the starter was sent a second time
// — so the thread takes a parameter out of the URL as soon as it has acted on
// it. Which conversation is open (`c`, `conversation`) is not one-shot and is
// never removed here, so a reload of `/?c=<id>` only resumes the thread.

/** Sent as the first message; both leave the URL when the starter is sent. */
export const WIZARD_STARTER_PARAMS: readonly string[] = ['starter', 'issue'];

/** Pins a profile; leaves the URL once the pin is applied. */
export const WIZARD_PROFILE_PARAMS: readonly string[] = ['profile'];

/**
 * `href` without the named query parameters, or null when it carries none of
 * them (nothing to rewrite — the caller leaves history alone). Every other
 * parameter and the hash stay as they are.
 */
export function withoutDeepLinkParams(href: string, names: readonly string[]): string | null {
  let url: URL;
  try {
    url = new URL(href);
  } catch {
    return null;
  }
  let changed = false;
  for (const name of names) {
    if (url.searchParams.has(name)) {
      url.searchParams.delete(name);
      changed = true;
    }
  }
  return changed ? url.toString() : null;
}
