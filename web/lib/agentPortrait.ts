/**
 * Create Agent → Generate Portrait, the parts with no React in them
 * (components/CreateAgentModal.tsx).
 *
 * `portraitRefusal` turns what `POST /v1/wizard/profiles/{name}/avatar/generate`
 * answered into the one line the modal shows. The route has four ways to say
 * no and the modal used to print the same sentence for all of them:
 *
 *   - 401 / 403: the request carried no valid API key;
 *   - 404: there is no saved profile under that name (the route draws for a
 *     profile on disk, which is why the modal saves before it generates);
 *   - 200 with `ok: false` and no backend: neither NVAPI_KEY nor a running
 *     ComfyUI, with the planner's one-line verdict in `plan`;
 *   - 200 with `ok: false` and a backend: that backend failed, with its
 *     error in `error`.
 *
 * The modal posts that call directly and spreads lib/api.ts
 * `getApiAuthHeaders()` into it, as every other call does.
 *
 * Pure: no imports, no DOM. `node --test lib/agentPortrait.test.mjs`.
 */

export type PortraitRefusalKind = 'unauthorized' | 'profile_missing' | 'no_backend' | 'failed';

/** What the generate call answered, as the modal read it off the response. */
export interface PortraitReply {
  /** HTTP status. */
  status: number;
  /** FastAPI's `detail` on a non-2xx answer. */
  detail?: unknown;
  /** The envelope's own words on an `ok: false` answer. */
  error?: unknown;
  hint?: unknown;
  /** The backend the planner picked (`nvidia` / `comfyui`); empty when none. */
  backend?: unknown;
  /** The planner's summary line. */
  plan?: unknown;
}

export interface PortraitRefusal {
  kind: PortraitRefusalKind;
  message: string;
}

/** A server string on one line: the no-backend hint is a bulleted list. */
function oneLine(value: unknown): string {
  if (typeof value !== 'string') return '';
  return value.replace(/\s*\n\s*(?:[•*-]\s+)?/g, ' ').trim();
}

/** FastAPI sends `detail` as a string, or as a list of `{ msg }` on a 422. */
function detailText(detail: unknown): string {
  if (typeof detail === 'string') return oneLine(detail);
  if (Array.isArray(detail)) {
    return detail
      .map(item => (item && typeof item === 'object' ? oneLine((item as { msg?: unknown }).msg) : ''))
      .filter(Boolean)
      .join('; ');
  }
  return '';
}

function sentence(text: string): string {
  return /[.!?…]$/.test(text) ? text : `${text}.`;
}

/**
 * Why no portrait came back, in the server's own words where it gave any.
 * `fallback` is the modal's line for an answer that carried no reason at all.
 */
export function portraitRefusal(
  reply: PortraitReply,
  options: { name: string; fallback: string },
): PortraitRefusal {
  const { status } = reply;
  const detail = detailText(reply.detail);
  const said = detail ? `: ${detail}` : '';

  if (status === 401 || status === 403) {
    return {
      kind: 'unauthorized',
      message: `The API did not accept this page's API key (HTTP ${status}${said}), so no portrait was drawn.`,
    };
  }
  if (status === 404) {
    return {
      kind: 'profile_missing',
      message:
        `The API has no saved agent called "${options.name}" to draw a portrait for (HTTP 404${said}). ` +
        'Press Generate Portrait again: it saves the agent before it draws.',
    };
  }
  if (status < 200 || status >= 300) {
    return { kind: 'failed', message: `The API could not draw the portrait (HTTP ${status}${said}).` };
  }

  const error = oneLine(reply.error);
  const hint = oneLine(reply.hint);
  const plan = oneLine(reply.plan);
  const backend = typeof reply.backend === 'string' && reply.backend !== 'none' ? reply.backend.trim() : '';

  // No backend at all: the planner's line is the short version of the
  // server's four-bullet hint, so lead with that.
  const nothingToDrawWith = !backend && (plan !== '' || /no (?:portrait|image) generator/i.test(error));
  if (nothingToDrawWith) {
    return {
      kind: 'no_backend',
      message:
        'No image generator is set up on this machine, so no portrait was drawn. ' +
        `${sentence(`The API says: ${plan || error}`)} ` +
        'Upload an image instead, or set one up and press Generate Portrait again.',
    };
  }
  if (!error && !hint) {
    return { kind: backend ? 'failed' : 'no_backend', message: options.fallback };
  }

  const base = [error, hint].filter(Boolean).map(sentence).join(' ');
  return {
    kind: 'failed',
    message: [
      base,
      backend && !base.includes(backend) ? `Backend: ${backend}.` : '',
      plan ? `Plan: ${plan}` : '',
    ]
      .filter(Boolean)
      .join(' '),
  };
}
