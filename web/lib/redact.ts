/**
 * Redaction for the Debug Report (app/api/debug/report/route.ts and
 * components/DebugReportButton.tsx).
 *
 * The report is made to be pasted into an issue, so it must not carry a
 * credential or the account name. Two things are masked and everything else
 * is left byte-for-byte (terminal colour codes aside), because a report that
 * hides too much cannot be triaged:
 *
 *   - API keys, tokens and passwords become `[redacted]`, the marker the
 *     Python reports use (nvh/integrations/diagnostics/report.py), so the two
 *     read alike.
 *   - The home directory prefix becomes `~` in every spelling a log line uses
 *     (C:\Users\name, C:/Users/name, C:\\Users\\name, /home/name,
 *     /Users/name, and %2Fhome%2Fname as a logged query string has it), so
 *     the account name is not in any path under it. A volume mounted under
 *     the account name (/media/name/…) loses that one folder name, and so
 *     does the home when it sits under some other root.
 *
 * A terminal colour code is dropped: it is noise in an issue, and a key or a
 * path glued to the letter that ends one would not read as a key or a path.
 *
 * It is pattern matching, so it is best effort: a name or a secret written
 * some other way (the account name in a sentence, a password with no label)
 * gets through, which is why the modal tells people to read before posting.
 *
 * Pure: no imports, no I/O. The route passes in the home directories it
 * knows; `node --test lib/redact.test.mjs` covers each shape.
 */

/** What a masked secret reads as. Same marker as the Python reports. */
export const REDACTED = '[redacted]';

export interface RedactOptions {
  /** Home directories to show as `~` whatever the account is called
   * (`os.homedir()`, `$HOME`, `%USERPROFILE%`). The usual /home/<name> and
   * C:\Users\<name> shapes are masked without it; this covers a home that
   * lives somewhere else or has a space in its name. */
  homeDirs?: readonly (string | null | undefined)[];
}

// ─── Terminal colour ─────────────────────────────────────────────────────────

// install.sh colours its output and tees it into install.log, so the last
// lines of that log read `ESC[0;32m/home/name/.nvh/venv/bin/nvhESC[0m`. The
// pattern is built from char codes so this file holds no control character.
const ESC = String.fromCharCode(27);
const BEL = String.fromCharCode(7);
const COLOUR =
  `${ESC}(?:` +
  '\\[[0-?]*[ -/]*[@-~]' + // colour, cursor and erase codes
  '|[()][0-9A-Za-z]' + // the character-set switch `tput sgr0` adds
  `|\\][^${BEL}${ESC}]*(?:${BEL}|${ESC}\\\\)` + // a window title or a hyperlink
  ')';
const ANSI = new RegExp(COLOUR, 'g');

// The `%` of a percent-escape in a logged URL, which is `%25` when the URL
// was encoded twice (`%252F`).
const PCT = '%(?:25){0,2}';

// The character before a key or a path can be a colour code, or, inside a
// JSON or repr string, an escape that ends in a letter or a digit: `\n`,
// `\t`, `\x1b[0;32m` (a colour code written out), `\u2192`, `%20`. Each is a
// boundary all the same.
const ESCAPE = [
  COLOUR,
  '\\\\(?:x1[bB]|u001[bB]|033|e)\\[[0-9;?]*[A-Za-z]',
  '\\\\[nrt]',
  '\\\\x[0-9A-Fa-f]{2}',
  '\\\\u[0-9A-Fa-f]{4}',
  '%[0-9A-Fa-f]{2}',
].join('|');

// ─── Secrets ─────────────────────────────────────────────────────────────────

// A key never starts in the middle of a word: `task-…` and `disk-…` are not `sk-…`.
const EDGE = `(^|[^A-Za-z0-9]|${ESCAPE})`;

/** Provider key shapes, recognisable with nothing around them. The length
 * floors keep ordinary words out: `xai-grok-2` is a model and
 * `hf_hub_download` is a function. */
const KEY_SHAPES = new RegExp(
  EDGE +
    '(?:' +
    [
      'c?sk-[A-Za-z0-9_-]{8,}', // OpenAI, Anthropic (sk-ant-), OpenRouter (sk-or-), DeepSeek, Cerebras (csk-)
      'gsk_[A-Za-z0-9]{20,}', // Groq
      'nvapi-[A-Za-z0-9_-]{20,}', // NVIDIA
      'xai-[A-Za-z0-9]{20,}', // xAI
      'AIza[A-Za-z0-9_-]{30,}', // Google
      'hf_[A-Za-z0-9]{20,}', // Hugging Face
      'gh[pousr]_[A-Za-z0-9]{20,}', // GitHub
      'github_pat_[A-Za-z0-9_]{20,}',
      'pplx-[A-Za-z0-9]{20,}', // Perplexity
      'pcsk_[A-Za-z0-9_]{20,}', // the three search / vector keys the providers page also knows
      'tvly-[A-Za-z0-9_-]{20,}',
      'brv-[A-Za-z0-9_-]{20,}',
      'fw_[A-Za-z0-9]{20,}', // Fireworks
      'hive_[A-Za-z0-9_-]{32,}', // nvHive's own API tokens (nvh/auth/auth.py)
      // A JWT. Its first part stops where another could start, so a run of
      // `-eyJ-eyJ-…` is not rescanned to its end from every `eyJ` in it.
      'eyJ(?:(?![-_]eyJ)[A-Za-z0-9_-]){8,}\\.[A-Za-z0-9_-]{8,}\\.[A-Za-z0-9_-]{8,}',
    ].join('|') +
    ')',
  'g',
);

/** `Authorization: Bearer <token>` and `Basic <base64>`, with or without the header name. */
const AUTH_SCHEME = /\b(Bearer|Basic)(\s+)([A-Za-z0-9._~+/=-]{8,})/gi;

/** Under the header's own name nobody writes prose: the word after the
 * scheme is the credential whatever it looks like. */
const AUTH_HEADER = /(authorization\\*["']?\s*[:=]\s*(?:\[\s*)?\\*["']?(?:Bearer|Basic|Token|ApiKey)[ \t]+)([^\s"'`,;\\]+)/gi;

/** `scheme://user:password@host`: only the password goes. The scheme has a
 * length cap so a long run of letters is not rescanned from each of them;
 * the user may be empty (`redis://:password@host`); and the password runs to
 * the last `@` before the path, because a password holds an `@` more often
 * than a host does. */
const URL_PASSWORD = /([a-z][a-z0-9+.-]{0,31}:\/\/[^\s/:@]*:)([^\s/]+)@/gi;

// `signature` is the presigned-URL kind (`X-Amz-Signature=`), which the Python report masks too.
const SECRET_WORDS = 'api[_-]?key|apikey|token|secret|password|passwd|authorization|bearer|signature';

/** The names that leave no doubt. After `token:` or `signature:` a sentence
 * is as likely as a credential ("invalid token: expired"); after
 * `password:`, `secret:` or `api_key:` the next word is the secret. */
const STRONG_NAME = /(?:api[_-]?key|secret|password|passwd)[\\"']*$/i;

/** …unless that word is one of these: it says something about the secret
 * ("invalid", "required", "must be at least…"), is the type in a signature
 * (`password: str`) or is the variable that holds it (`'X-Hive-API-Key': key`). */
const NOT_A_SECRET = new RegExp(
  `^(?:${[
    'a|an|and|are|as|at|be|been|by|can|cannot|could|did|do|does|for|from|has|have|if|in|is|it',
    'may|must|no|not|of|on|or|should|that|the|this|to|too|was|were|will|with|yes|you|your',
    'changed|configured|denied|disabled|empty|enabled|error|expected|expired|failed|field|hidden',
    'incorrect|invalid|masked|ok|optional|provided|rejected|removed|required|set|unbound|unknown|value|wrong',
    'argument|flag|needs|option|requires|takes',
    'any|bool|boolean|bytes|int|number|str|string',
    'api[_-]?key|key|passwd|password|secret|token',
  ].join('|')})$`,
  'i',
);

// A quoted value, read the way the string was written: `\"` inside it is not
// its end. When the pair sits inside a JSON string itself
// (`{\"password\": \"hunter2\"}`) both quotes carry a backslash, the same
// number each. Group 3 is that run of backslashes and group 4 the quote.
const QUOTED = '(\\\\*)(["\'])((?:\\3\\\\(?:\\3\\\\|\\3\\4|(?!\\4)[^\\\\\\r\\n])|(?!\\4)[^\\\\\\r\\n])*)\\3\\4';

// A bare value does not begin at a quote: one that was never closed is left
// alone. Nor does it take the backslash of an escaped quote that closes the
// string it sits in (`\"note\": \"password: hunter2\"`).
const BARE = '(?!\\\\*["\'])';
const BACKSLASHES = '\\\\+(?![\\\\"\'])';

// After a tight `=` the value ends where the next field starts. `&`, `;` and
// `,` start one in a query string, a connection string and a call; followed
// by anything else they are part of the secret (`DB_PASSWORD=Tr0ub4dor&3`).
const TIGHT = `${BARE}(?:[^\\s"',;&<>\\\\]|${BACKSLASHES}|[&;,](?![\\w.%\\[\\]-]{0,64}=|[\\s"']|$))+`;
const LOOSE = `${BARE}(?:[^\\s"'\\\\]|${BACKSLASHES})+`;

// What code puts between a name and its value besides `=` and `:`.
const OPERATOR = '=>|:=|[!=]==?';

/** A name that ENDS in one of the secret words, then `=` or `:`, then a
 * value: KEY=VALUE, a query string, JSON `"key": "value"`, YAML, a header
 * line. Ending the name is what keeps `max_tokens=4096` and `token_count: 12`.
 * The value is quoted (groups 2 to 5), or bare after a tight `=` (6, 7), or
 * bare after a colon or a spaced `=`, where it runs to the next space (8, 9). */
const NAMED_SECRET = new RegExp(
  `((?:${SECRET_WORDS})\\\\*["']?)` +
    `(?:(\\s*(?:${OPERATOR}|[:=])\\s*)${QUOTED}` +
    `|(=)(${TIGHT})` +
    `|(\\s*(?:${OPERATOR}|:)\\s*|\\s+=\\s*|=\\s+)(${LOOSE}))`,
  'gi',
);

/** A URL inside a URL spells the pair `token%3Dvalue%26next%3D…`. */
const ENCODED_PAIR = new RegExp(`((?:${SECRET_WORDS})${PCT}3[Dd])((?:(?!${PCT}26)[^\\s"',;&<>])+)`, 'gi');

/** `--api-key my-dev-key`: on a command line the value is the next word. */
const FLAG_SECRET = new RegExp(
  `(--[A-Za-z0-9_-]{0,40}?(?:${SECRET_WORDS}))([ \\t]+)("[^"\\r\\n]*"|'[^'\\r\\n]*'|(?!-)[^\\s"']+)`,
  'gi',
);

/** Any other name ending in `key` (`private_key`, `access_key`, plain `key`)
 * is masked only when its value is one long run of hex / base64 characters,
 * so `cache key: llama3` stays. The run is taken whole, dots included, and
 * judged in maskLongKey: a lookahead here would rescan it from every `key=`
 * inside it. */
const LONG_AFTER_KEY = /(key\\*["']?\s*(?:=>|:=|[!=]==?|[:=])\s*\\*["']?)([A-Za-z0-9][A-Za-z0-9+/=_.-]{23,})/gi;

const SECRET_NAME = new RegExp(`(?:${SECRET_WORDS})$`, 'i');
const LONG_VALUE = /^[A-Za-z0-9][A-Za-z0-9+/=_-]{23,}$/;

/** Where the secret comes from, not the secret: a call or a subscript
 * (`os.environ.get(`, `self._tokens[provider]`, `resolve_key(name,`), the
 * environment variable a config file names (`api_key: ${SOME_API_KEY}`,
 * `${SOME_API_KEY:-anonymous}`), or a URL, whose own password and keys the
 * other rules mask. One plain word and a number in brackets is not code:
 * `Summer[2026]` is a password, `auth_header[7:]` and `secrets.token_hex(16)`
 * are not. */
const REFERENCE =
  /^(?:[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*[([](?:$|[A-Za-z_$)\]*{[(])|(?=[\w$.]*[_.])[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*[([]|\$\{|[$%][A-Z_][A-Z0-9_]*%?[)\]}>.,;:`]*$|[A-Za-z][A-Za-z0-9+.-]{0,31}:\/\/)/;

/** A value that says "there is no secret here"; hiding it would hide the diagnosis. */
function isPlaceholder(value: string): boolean {
  return value === '' || /^(?:none|null|nil|true|false|undefined|unset|missing|\[redacted\])$/i.test(value);
}

/** Tells a credential from a word of prose: one unbroken run with a digit in
 * it, or camel-cased, or simply long, or holding the punctuation a password
 * has and a word does not. `expired` and `authentication` are not. */
function looksLikeCredential(value: string): boolean {
  if (value.length < 8) return false;
  return /\d/.test(value) || value.length >= 20 || /[a-z][A-Z]/.test(value) || /[!@#$%^&*|\\]/.test(value);
}

/** Where the run of `chars` that ends `text` begins. A loop, not `/[,;]+$/`:
 * the regex rescans a long run of commas from every one of them. */
function trailing(text: string, chars: string): number {
  let at = text.length;
  while (at > 0 && chars.includes(text[at - 1])) at -= 1;
  return at;
}

/** A bare value as it is judged: without the punctuation that closes the
 * clause around it (`false}` in `{secret: false}`, `expired.` ending a
 * sentence). A value that is already masked keeps its bracket. */
function core(value: string): string {
  const end = trailing(value, '.,:;!?)]}>');
  return value.startsWith(REDACTED) && end < REDACTED.length ? REDACTED : value.slice(0, end);
}

function maskNamed(
  match: string,
  name: string,
  quotedSep: string | undefined,
  escape: string | undefined,
  quote: string | undefined,
  quoted: string | undefined,
  _tightSep: string | undefined,
  tight: string | undefined,
  looseSep: string | undefined,
  loose: string | undefined,
): string {
  if (quote !== undefined) {
    if (isPlaceholder(quoted ?? '')) return match;
    return `${name}${quotedSep}${escape}${quote}${REDACTED}${escape}${quote}`;
  }
  // `KEY=value` with no spaces is an env line or a query string: whatever
  // follows is the secret.
  if (tight !== undefined) return isPlaceholder(core(tight)) ? match : `${name}=${REDACTED}`;
  // After a colon or a spaced `=` the line may be prose or code ("invalid
  // token: expired", `token = get_token()`). The comma or semicolon that
  // ends the clause stays where it was.
  const value = loose ?? '';
  const cut = trailing(value, ',;');
  const bare = value.slice(0, cut);
  const judged = core(bare);
  if (!judged || isPlaceholder(judged) || REFERENCE.test(bare)) return match;
  // A value that opens a bracket is a note or a template (`<not set>`,
  // `(hidden)`, `{name}`), and `${HIVE_API_KEY:-}` in a shell script is a
  // default, not a label and its value.
  if ('([{<'.includes(bare[0])) return match;
  if (looseSep === ':=' || (looseSep === ':' && '-+?'.includes(bare[0]))) return match;
  // A label alone on its line gets the careful rule whatever the name is:
  // what follows on the next line is as likely to be the next field.
  const labelled = STRONG_NAME.test(name) && !/[\r\n]/.test(looseSep ?? '');
  if (labelled ? NOT_A_SECRET.test(judged) : !looksLikeCredential(judged)) return match;
  return `${name}${looseSep}${REDACTED}${value.slice(cut)}`;
}

function maskFlag(match: string, flag: string, gap: string, value: string): string {
  const quote = value[0] === '"' || value[0] === "'" ? value[0] : '';
  const judged = quote ? value.slice(1, -1) : core(value);
  if (!judged || isPlaceholder(judged)) return match;
  // Help text names the flag too: "--token is required", `--api-key TEXT`, `--token <TOKEN>`.
  if (NOT_A_SECRET.test(judged) || /^[A-Z][A-Z_]*$/.test(judged) || '([{<'.includes(judged[0])) return match;
  return `${flag}${gap}${quote}${REDACTED}${quote}`;
}

function maskLongKey(match: string, label: string, run: string): string {
  // A dot inside the run makes it a file name or a host, not a key. The dot
  // that ends a sentence is not inside it.
  const end = trailing(run, '.');
  const value = run.slice(0, end);
  return value.length >= 24 && !value.includes('.') ? `${label}${REDACTED}${run.slice(end)}` : match;
}

function maskSecrets(text: string): string {
  return text
    .replace(KEY_SHAPES, `$1${REDACTED}`)
    .replace(AUTH_HEADER, (match: string, label: string, token: string) =>
      // `Bearer <key>` and `Bearer $HIVE_API_KEY` are how the docs and an error message say it.
      isPlaceholder(core(token)) || token[0] === '<' || REFERENCE.test(token) ? match : `${label}${REDACTED}`,
    )
    .replace(AUTH_SCHEME, (match: string, scheme: string, gap: string, token: string) =>
      looksLikeCredential(token) ? `${scheme}${gap}${REDACTED}` : match,
    )
    .replace(URL_PASSWORD, `$1${REDACTED}@`)
    .replace(NAMED_SECRET, maskNamed)
    .replace(ENCODED_PAIR, (match: string, label: string, value: string) =>
      isPlaceholder(core(value)) ? match : `${label}${REDACTED}`,
    )
    .replace(FLAG_SECRET, maskFlag)
    .replace(LONG_AFTER_KEY, maskLongKey);
}

// ─── Home directory ──────────────────────────────────────────────────────────

// A one-letter compiler flag takes its value with no space between them:
// `-I/home/name/include`, `/IC:\Users\name\include`.
const FLAG = `(?:^|[\\s"'=])[-/][A-Za-z]`;

// A home path starts a token: `/mnt/data/home/x` and a URL's `/home/x` are not one.
const PATH_EDGE = `(^|[^A-Za-z0-9._~-]|${ESCAPE}|${FLAG})`;
const DRIVE_EDGE = `(^|[^A-Za-z0-9]|${ESCAPE}|${FLAG})`;

// A logged query string spells `/` as `%2F`, `\` as `%5C` and `:` as `%3A`
// (`GET /v1/setup/boot-preflight?home_dir=%2Fhome%2Fname`).
const ENCODED_SLASH = `${PCT}(?:2[Ff]|5[Cc])`;
const SLASH = `(?:/|${PCT}2[Ff])`;
const ANY_SLASH = `(?:[\\\\/]|${ENCODED_SLASH})`;
const COLON = `(?::|${PCT}3[Aa])`;

// Between two parts of a path: one separator, or the two to eight a
// JSON-escaped path has. The cap keeps a long run of slashes from being
// rescanned from each of them.
const SEPARATORS = `${ANY_SLASH}{1,8}`;

// One character of an account's folder name. The name ends at a separator,
// raw or encoded, and at the punctuation that ends a field around it: the
// `,` or `;` of a list of paths, the `&` of a query string, a bracket, the
// colour code that switches the colour back off.
const NAME_CHAR = `(?:(?!${ENCODED_SLASH})[^\\\\/\\s"'<>:|*?&,;=()\\[\\]{}${ESC}])`;

/** C:\Users\<name>, with `\`, `/`, JSON-escaped `\\` or `%5C` between the
 * parts. Public and Default are Windows' own folders, not an account. */
const WINDOWS_HOME = new RegExp(
  `${DRIVE_EDGE}[A-Za-z]${COLON}${SEPARATORS}Users${SEPARATORS}` +
    `(?!(?:Public|Default)(?!${NAME_CHAR}))${NAME_CHAR}+`,
  'gi',
);

/** /home/<name> and macOS /Users/<name>, also behind a WSL or Git Bash drive
 * mount (/mnt/c/Users/<name>, /c/Users/<name>), with `/` or `%2F`. */
const POSIX_HOME = new RegExp(
  `${PATH_EDGE}(?:(?:${SLASH}mnt)?${SLASH}[A-Za-z])?${SLASH}(?:home|Users)${SLASH}` +
    `(?!Shared(?!${NAME_CHAR}))${NAME_CHAR}+`,
  'g',
);

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

/** One part of a path as a pattern that also matches the way a URL spells
 * it: `John Smith` is `John%20Smith` or `John+Smith` in a query string. */
function partPattern(part: string): string {
  let out = '';
  for (const ch of part) {
    const literal = escapeRegExp(ch);
    if (/[A-Za-z0-9._~-]/.test(ch)) {
      out += literal;
      continue;
    }
    let encoded = '';
    for (const byte of new TextEncoder().encode(ch)) {
      const hex = byte.toString(16).padStart(2, '0');
      encoded += PCT + hex.replace(/[a-f]/g, digit => `[${digit.toUpperCase()}${digit}]`);
    }
    out += ch === ' ' ? `(?:${literal}|\\+|${encoded})` : `(?:${literal}|${encoded})`;
  }
  return out;
}

/** What the known home directories compile to. */
interface HomeRules {
  /** The home itself, in either slash style, JSON-escaped or percent-encoded. */
  homes: RegExp[];
  /** /media/<account> and /run/media/<account>: where Linux mounts a second
   * volume, and one of the places install.sh looks for a roomier NVH_HOME. */
  mounts: RegExp[];
  /** The same path where it does not start a token: under some other root
   * (/host/home/<account>, \\wsl$\Ubuntu\home\<account>) or glued to the
   * word before it. */
  nested: RegExp[];
}

/** One rule set per known home, longest first. A one-part path ("/", "C:\",
 * "/root") is skipped: it names no account, and masking it would turn
 * unrelated paths into `~`. */
function homeRules(homeDirs: RedactOptions['homeDirs']): HomeRules {
  const seen = new Set<string>();
  const rules: HomeRules = { homes: [], mounts: [], nested: [] };
  const homes = (homeDirs ?? [])
    .filter((home): home is string => typeof home === 'string')
    .map(home => home.trim().replace(/[\\/]+$/, ''))
    .sort((a, b) => b.length - a.length);
  for (const home of homes) {
    const parts = home.split(/[\\/]+/);
    if (seen.has(home) || parts.filter(Boolean).length < 2) continue;
    seen.add(home);
    const names = parts.map(partPattern);
    // The same drive read through a mount: /c/… in Git Bash, /mnt/c/… in
    // WSL, /cygdrive/c/… in Cygwin.
    const drive = /^([A-Za-z]):$/.exec(parts[0]);
    if (drive) names[0] = `(?:${drive[1]}${COLON}|(?:${ANY_SLASH}(?:mnt|cygdrive))?${ANY_SLASH}${drive[1]})`;
    const account = `${names[names.length - 1]}(?![A-Za-z0-9._-])`;
    const parent = names.slice(0, -1).map(name => name + SEPARATORS).join('');
    // Windows paths compare without case; POSIX ones do not.
    const windows = /^[A-Za-z]:/.test(home);
    const flags = windows ? 'gi' : 'g';
    rules.homes.push(new RegExp(`${PATH_EDGE}${parent}${account}`, flags));
    rules.nested.push(new RegExp(`(${parent})${account}`, flags));
    if (!windows) {
      rules.mounts.push(new RegExp(`${PATH_EDGE}((?:${SLASH}run)?${SLASH}media${SLASH})${account}`, 'g'));
    }
  }
  return rules;
}

function maskHome(text: string, rules: HomeRules): string {
  let out = text;
  for (const pattern of rules.homes) out = out.replace(pattern, '$1~');
  // Not a home, so not `~`: only the account's own folder name goes.
  for (const pattern of rules.mounts) out = out.replace(pattern, `$1$2${REDACTED}`);
  for (const pattern of rules.nested) out = out.replace(pattern, `$1${REDACTED}`);
  return out.replace(WINDOWS_HOME, '$1~').replace(POSIX_HOME, '$1~');
}

// ─── Public surface ──────────────────────────────────────────────────────────

function redactWith(text: string, homes: HomeRules): string {
  // Colour codes go before the rules run, so each reads the line as a
  // terminal shows it. Keys and paths are found first, while a code still
  // marks where one starts: without it `doneESC[32m/home/name` is one word.
  let out = text;
  if (out.includes(ESC)) out = maskHome(out.replace(KEY_SHAPES, `$1${REDACTED}`), homes).replace(ANSI, '');
  // A pass can uncover a shape the one before hid (a key glued to a path),
  // so run to a fixed point: redacting a redacted line changes nothing. Two
  // passes settle every case in the tests; the cap bounds a pathological line.
  for (let pass = 0; pass < 4; pass += 1) {
    const next = maskSecrets(maskHome(out, homes));
    if (next === out) break;
    out = next;
  }
  return out;
}

/** One string with secrets and the home directory masked. */
export function redactText(text: string, options: RedactOptions = {}): string {
  if (!text) return text;
  return redactWith(text, homeRules(options.homeDirs));
}

function walk(value: unknown, key: string, homes: HomeRules): unknown {
  if (typeof value === 'string') {
    // The field's own name can say the whole value is a secret.
    if (SECRET_NAME.test(key) && !isPlaceholder(value)) return REDACTED;
    if (/key$/i.test(key) && LONG_VALUE.test(value)) return REDACTED;
    return value ? redactWith(value, homes) : value;
  }
  if (Array.isArray(value)) return value.map(item => walk(item, key, homes));
  if (value !== null && typeof value === 'object') {
    const out: Record<string, unknown> = {};
    for (const [name, item] of Object.entries(value)) {
      out[redactWith(name, homes)] = walk(item, name, homes);
    }
    return out;
  }
  return value;
}

/** Every string inside a JSON-shaped value masked; numbers, booleans and the
 * structure are kept. A string under a secret-named field (`api_key`,
 * `token`, …) is masked whole, as the Python reports do. */
export function redactDeep<T>(value: T, options: RedactOptions = {}): T {
  return walk(value, '', homeRules(options.homeDirs)) as T;
}
