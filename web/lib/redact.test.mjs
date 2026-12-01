// Tests for lib/redact.ts — what the Debug Report masks before it leaves the
// server (app/api/debug/report/route.ts): keys, tokens and passwords become
// [redacted], the home directory becomes ~, and nothing else moves.
//
//     cd web && node --test lib/redact.test.mjs

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { REDACTED, redactDeep, redactText } from './redact.ts';

// Key-shaped strings are assembled here, never written out whole, so no
// secret scanner mistakes this file for a leak.
const run = (n, alphabet = 'aB3dE6gH') => alphabet.repeat(Math.ceil(n / alphabet.length)).slice(0, n);
const hex = n => run(n, '0123456789abcdef');
const BS = '\\';
// The colour codes install.sh writes into install.log (G and N there).
const ESC = String.fromCharCode(27);
const GREEN = `${ESC}[0;32m`;
const RESET = `${ESC}[0m`;

const OPENAI = `sk-${run(48)}`;
const KEYS = [
  ['OpenAI', OPENAI],
  ['OpenAI project', `sk-proj-${run(40)}`],
  ['Anthropic', `sk-ant-api03-${run(40)}`],
  ['OpenRouter', `sk-or-v1-${hex(64)}`],
  ['Cerebras', `csk-${run(40)}`],
  ['Groq', `gsk_${run(52)}`],
  ['NVIDIA', `nvapi-${run(60)}`],
  ['xAI', `xai-${run(60)}`],
  ['Google', `AIza${run(35)}`],
  ['Hugging Face', `hf_${run(34)}`],
  ['GitHub classic', `ghp_${run(36)}`],
  ['GitHub OAuth', `gho_${run(36)}`],
  ['GitHub fine-grained', `github_pat_${run(22)}_${run(59)}`],
  ['Perplexity', `pplx-${run(48)}`],
  ['pcsk_', `pcsk_${run(40)}`],
  ['Tavily', `tvly-${run(32)}`],
  ['Brave', `brv-${run(32)}`],
  ['Fireworks', `fw_${run(24)}`],
  ['nvHive token', `hive_${run(43)}`],
  ['JWT', `eyJ${run(20)}.eyJ${run(30)}.${run(43)}`],
];

for (const [name, key] of KEYS) {
  test(`a bare ${name} key is masked wherever it sits in a line`, () => {
    assert.equal(redactText(key), REDACTED);
    assert.equal(
      redactText(`2026-11-30 12:00:01 WARNING provider rejected ${key} (HTTP 401)`),
      `2026-11-30 12:00:01 WARNING provider rejected ${REDACTED} (HTTP 401)`,
    );
    assert.equal(redactText(`key="${key}",`), `key="${REDACTED}",`);
  });
}

// [what it is, the line as logged, the line as reported]
const MASKED = [
  ['Authorization header', `Authorization: Bearer ${run(32)}`, 'Authorization: Bearer [redacted]'],
  ['lower-case bearer', `authorization: bearer ${hex(40)}`, 'authorization: bearer [redacted]'],
  ['Basic credentials', 'Authorization: Basic dXNlcjpwYXNzd29yZA==', 'Authorization: Basic [redacted]'],
  ['X-Hive-API-Key header', 'X-Hive-API-Key: local-dev-key-1', 'X-Hive-API-Key: [redacted]'],
  ['x-api-key header', `x-api-key: ${hex(32)}`, 'x-api-key: [redacted]'],
  ['env line', 'HIVE_API_KEY=hunter2', 'HIVE_API_KEY=[redacted]'],
  ['quoted env line', 'export GROQ_API_KEY="abc"', 'export GROQ_API_KEY="[redacted]"'],
  ['password env line', 'DB_PASSWORD=p4ss', 'DB_PASSWORD=[redacted]'],
  ['client secret', 'client_secret=abc', 'client_secret=[redacted]'],
  ['bearer as a name', 'bearer=abc', 'bearer=[redacted]'],
  [
    'query string',
    'GET /?hive_api_key=abc&token=def&mode=council HTTP/1.1',
    'GET /?hive_api_key=[redacted]&token=[redacted]&mode=council HTTP/1.1',
  ],
  ['JSON pair', '{"api_key": "abc", "model": "llama3"}', '{"api_key": "[redacted]", "model": "llama3"}'],
  ['compact JSON pair', '{"access_token":"abc.def","expires_in":3600}', '{"access_token":"[redacted]","expires_in":3600}'],
  ['camel-case JSON name', '{"apiKey": "abc"}', '{"apiKey": "[redacted]"}'],
  ['Python repr', "{'password': 'hunter2'}", "{'password': '[redacted]'}"],
  ['YAML value', 'password: changeme123', 'password: [redacted]'],
  ['spaced assignment of a credential', `token = ${hex(32)}`, 'token = [redacted]'],
  ['long base64 after a key name', `private_key: ${run(40)}`, 'private_key: [redacted]'],
  ['long hex after "key"', `"key": "${hex(32)}"`, '"key": "[redacted]"'],
  ['AWS-style secret key', `secret_access_key=${run(40)}`, 'secret_access_key=[redacted]'],
  ['password inside a URL', 'proxy https://user:hunter2@proxy.local:8080/x', 'proxy https://user:[redacted]@proxy.local:8080/x'],
  [
    'presigned URL signature',
    `GET https://blobs.example/sha256/ab?X-Amz-Date=20261130T000000Z&X-Amz-Signature=${hex(64)}: timeout`,
    'GET https://blobs.example/sha256/ab?X-Amz-Date=20261130T000000Z&X-Amz-Signature=[redacted] timeout',
  ],

  ['Windows home', `C:${BS}Users${BS}alice${BS}.nvh${BS}logs`, `~${BS}.nvh${BS}logs`],
  ['Windows home, forward slashes', 'C:/Users/alice/.nvh', '~/.nvh'],
  ['Windows home, JSON-escaped', `"C:${BS}${BS}Users${BS}${BS}alice${BS}${BS}.nvh"`, `"~${BS}${BS}.nvh"`],
  ['Windows home, lower-case drive', `d:${BS}users${BS}Alice${BS}x.log`, `~${BS}x.log`],
  ['Linux home', 'spawn /home/kiosk/nvhive/bin EACCES', 'spawn ~/nvhive/bin EACCES'],
  ['quoted Linux home', 'open("/home/kiosk/.nvh/config.yaml")', 'open("~/.nvh/config.yaml")'],
  ['macOS home', '/Users/alice/Library/Logs', '~/Library/Logs'],
  ['WSL mount', '/mnt/c/Users/alice/x', '~/x'],
  ['Git Bash mount', '/c/Users/alice/x', '~/x'],
  ['every home on a PATH line', 'PATH=/home/kiosk/bin:/home/kiosk/.local/bin', 'PATH=~/bin:~/.local/bin'],
  ['a home that ends the line', 'NVH_HOME: /home/kiosk', 'NVH_HOME: ~'],
  ['every home in a list', 'HOME=/home/kiosk;PATH=/home/kiosk/bin,/home/kiosk/.local/bin', 'HOME=~;PATH=~/bin,~/.local/bin'],
  ['a home in brackets', '(/home/kiosk)', '(~)'],

  // A terminal colour code ends in a letter, so the key or path after it
  // does not follow a boundary. The codes themselves are dropped.
  [
    'coloured path, the line install.sh ends on',
    `  ${GREEN}Start now:${RESET} ${GREEN}nvh${RESET} or ${GREEN}/home/kiosk/.nvh/venv/bin/nvh${RESET}`,
    '  Start now: nvh or ~/.nvh/venv/bin/nvh',
  ],
  ['coloured path that ends the line', `using ${GREEN}/home/kiosk${RESET}`, 'using ~'],
  ['coloured Windows path', `${GREEN}C:${BS}Users${BS}alice${BS}.nvh${RESET}`, `~${BS}.nvh`],
  ['coloured NVIDIA key', `${ESC}[32mnvapi-${run(64)}${RESET}`, '[redacted]'],
  ['coloured OpenAI key', `saw ${ESC}[1;31m${OPENAI}${RESET} in the log`, 'saw [redacted] in the log'],
  ['colour code glued to the word before a path', `done${GREEN}/home/kiosk/x${RESET}`, 'done~/x'],
  ['colour code glued to the word before a key', `ok${GREEN}${OPENAI}${RESET}`, 'ok[redacted]'],
  ['colour reset the way tput writes it', `${ESC}(B${ESC}[m/home/kiosk/x`, '~/x'],
  ['coloured bearer token', `Authorization: Bearer ${ESC}[33m${run(32)}${RESET}`, 'Authorization: Bearer [redacted]'],
  ['coloured password', `password: ${ESC}[1mhunter2${RESET}`, 'password: [redacted]'],
  ['colour code written out in a repr', `'${BS}x1b[0;32m/home/kiosk/.nvh${BS}x1b[0m'`, `'${BS}x1b[0;32m~/.nvh${BS}x1b[0m'`],
  ['colour code written out in JSON', `"${BS}u001b[32m${OPENAI}${BS}u001b[0m"`, `"${BS}u001b[32m[redacted]${BS}u001b[0m"`],
  ['colour code written out in a shell trace', `+ echo '${BS}033[0;32m/home/kiosk'`, `+ echo '${BS}033[0;32m~'`],

  // Inside a JSON or repr string a line break is the two characters `\n`,
  // and the `n` is a letter.
  [
    'keys after a literal \\n in a repr',
    `content='my keys:${BS}nsk-proj-${run(40)}${BS}ngsk_${run(52)}'`,
    `content='my keys:${BS}n[redacted]${BS}n[redacted]'`,
  ],
  ['key after a literal \\t in JSON', `{"line": "key${BS}tnvapi-${run(64)}"}`, `{"line": "key${BS}t[redacted]"}`],
  ['key after a literal \\r\\n', `"a${BS}r${BS}n${OPENAI}"`, `"a${BS}r${BS}n[redacted]"`],
  ['path after a literal \\n in a repr', `paths='a${BS}n/home/kiosk/x'`, `paths='a${BS}n~/x'`],
  ['path after a literal \\t in JSON', `{"out": "a${BS}t/home/kiosk/x"}`, `{"out": "a${BS}t~/x"}`],
  ['Windows path after a literal \\n', `"a${BS}nC:${BS}${BS}Users${BS}${BS}alice${BS}${BS}x"`, `"a${BS}n~${BS}${BS}x"`],
  ['key after a unicode escape', `"${BS}u2192${OPENAI}"`, `"${BS}u2192[redacted]"`],
  ['key after %20 in a logged URL', `GET /?q=my%20key%20is%20${OPENAI} HTTP/1.1`, 'GET /?q=my%20key%20is%20[redacted] HTTP/1.1'],
  ['compiler flag glued to a path', 'gcc -I/home/kiosk/.nvh/venv/include -L/home/kiosk/lib', 'gcc -I~/.nvh/venv/include -L~/lib'],
  ['compiler flag glued to a Windows path', `cl.exe -IC:${BS}Users${BS}alice${BS}src`, `cl.exe -I~${BS}src`],

  // The WebUI's own requests carry the home in a query string, and uvicorn
  // logs the query string as sent: `/` is %2F, `\` is %5C and `:` is %3A.
  [
    'percent-encoded home in an access log',
    'INFO: 127.0.0.1:49464 - "GET /v1/setup/boot-preflight?home_dir=%2Fhome%2Fkiosk%2F.nvh HTTP/1.1" 200 OK',
    'INFO: 127.0.0.1:49464 - "GET /v1/setup/boot-preflight?home_dir=~%2F.nvh HTTP/1.1" 200 OK',
  ],
  ['percent-encoded home, lower-case hex', '"GET /x?home_dir=%2fhome%2fkiosk%2f.nvh HTTP/1.1"', '"GET /x?home_dir=~%2f.nvh HTTP/1.1"'],
  ['percent-encoded home that ends its field', 'GET /x?home_dir=%2Fhome%2Fkiosk&mode=1', 'GET /x?home_dir=~&mode=1'],
  ['percent-encoded macOS home', '?p=%2FUsers%2Falice%2FLibrary', '?p=~%2FLibrary'],
  ['percent-encoded Windows home', '"GET /x?home_dir=C%3A%5CUsers%5Calice%5C.nvh HTTP/1.1"', '"GET /x?home_dir=~%5C.nvh HTTP/1.1"'],
  ['percent-encoded Windows home, lower-case hex', '?home_dir=c%3a%5cusers%5calice%5c.nvh', '?home_dir=~%5c.nvh'],
  ['percent-encoded Windows home, forward slashes', '?home_dir=C%3A%2FUsers%2Falice%2F.nvh&x=1', '?home_dir=~%2F.nvh&x=1'],
  ['Windows home as encodeURI leaves it', '?home_dir=C:%5CUsers%5Calice%5C.nvh', '?home_dir=~%5C.nvh'],
  ['home in a URL that was encoded twice', '?next=%2Fsetup%3Fhome_dir%3D%252Fhome%252Fkiosk%252F.nvh', '?next=%2Fsetup%3Fhome_dir%3D~%252F.nvh'],
  ['home after an encoded =', '?next=%2Fsetup%3Fhome_dir%3D%2Fhome%2Fkiosk', '?next=%2Fsetup%3Fhome_dir%3D~'],
  ['raw home in a query string', 'GET /x?home_dir=/home/kiosk&mode=1', 'GET /x?home_dir=~&mode=1'],
  ['raw Windows home in a query string', `GET /x?home_dir=C:${BS}Users${BS}alice&mode=1`, 'GET /x?home_dir=~&mode=1'],

  // A label that leaves no doubt: what follows it is the secret, whatever
  // it looks like.
  ['password with punctuation', 'Password: Summer2026!', 'Password: [redacted]'],
  ['password after a spaced =', 'password = Summer2026!', 'password = [redacted]'],
  ['short password', 'password: hunter2', 'password: [redacted]'],
  ['password with an ampersand', 'smtp password: Tr0ub4dor&3', 'smtp password: [redacted]'],
  ['env password with an ampersand', 'DB_PASSWORD=Tr0ub4dor&3', 'DB_PASSWORD=[redacted]'],
  ['connection string', 'Server=db;Password=Tr0ub4dor;3;Database=x', 'Server=db;Password=[redacted];Database=x'],
  ['password in a log line', 'login failed password: letmein from 10.0.0.1', 'login failed password: [redacted] from 10.0.0.1'],
  ['password then a comma', 'password: hunter2, user: root', 'password: [redacted], user: root'],
  ['password that looks like a subscript', 'password: Summer[2026]', 'password: [redacted]'],
  ['hand-chosen key in the X-Hive-API-Key header', 'X-Hive-API-Key: mysecretkey', 'X-Hive-API-Key: [redacted]'],
  ['hand-chosen key in the x-api-key header', 'x-api-key: letmeinplease', 'x-api-key: [redacted]'],
  ['hand-chosen HIVE_API_KEY under its own label', 'HIVE_API_KEY: my-dev-key', 'HIVE_API_KEY: [redacted]'],
  ['short HIVE_API_KEY set in PowerShell', '$env:HIVE_API_KEY = abcdefg', '$env:HIVE_API_KEY = [redacted]'],
  ['plain word after Authorization: Bearer', 'Authorization: Bearer mysecrettoken', 'Authorization: Bearer [redacted]'],
  ['Authorization: Token', `Authorization: Token ${hex(40)}`, 'Authorization: Token [redacted]'],
  ['Authorization as a list of values', '"authorization": ["Bearer mysecrettoken"]', '"authorization": ["Bearer [redacted]"]'],
  ['command-line flag', 'nvh serve --api-key my-dev-key', 'nvh serve --api-key [redacted]'],
  ['command-line flag, quoted value', 'tool --secret "two words" run', 'tool --secret "[redacted]" run'],
  ['Go assignment', 'password := "hunter2"', 'password := "[redacted]"'],
  ['Ruby hash', ':password => hunter2,', ':password => [redacted],'],
  ['comparison', "if (apiKey === 'hunter2') {", "if (apiKey === '[redacted]') {"],
  ['JSON inside a JSON string', `{${BS}"password${BS}": ${BS}"hunter2${BS}"}`, `{${BS}"password${BS}": ${BS}"[redacted]${BS}"}`],
  ['key in JSON inside a JSON string', `{${BS}"api_key${BS}": ${BS}"${hex(32)}${BS}"}`, `{${BS}"api_key${BS}": ${BS}"[redacted]${BS}"}`],
  [
    'JSON escaped twice',
    `{${BS.repeat(3)}"password${BS.repeat(3)}": ${BS.repeat(3)}"hunter2${BS.repeat(3)}"}`,
    `{${BS.repeat(3)}"password${BS.repeat(3)}": ${BS.repeat(3)}"[redacted]${BS.repeat(3)}"}`,
  ],
  ['escaped quote inside a value', `"password": "ab${BS}"cd-secret"`, '"password": "[redacted]"'],
  ['escaped quote inside a nested value', `{${BS}"password${BS}": ${BS}"ab${BS.repeat(3)}"cd-secret${BS}"}`, `{${BS}"password${BS}": ${BS}"[redacted]${BS}"}`],
  ['value that ends in an escaped backslash', `password: "a${BS}${BS}" and token: "b"`, 'password: "[redacted]" and token: "[redacted]"'],
  ['bare value before the quote that closes a nested string', `{${BS}"note${BS}": ${BS}"password: hunter2${BS}"}`, `{${BS}"note${BS}": ${BS}"password: [redacted]${BS}"}`],
  ['secret in a URL inside a URL', '?next=%2Fx%3Ftoken%3Dhunter2%26a%3D1', '?next=%2Fx%3Ftoken%3D[redacted]%26a%3D1'],
  ['encoded & inside a query-string password', 'GET /?password=a%26b%3Dc&x=1 HTTP/1.1', 'GET /?password=[redacted]&x=1 HTTP/1.1'],
  ['URL password that holds an @', 'postgres://admin:p@ssw0rd@db.local:5432/x', 'postgres://admin:[redacted]@db.local:5432/x'],
  ['URL password with no user', 'redis://:hunter2@localhost:6379/0', 'redis://:[redacted]@localhost:6379/0'],
  ['long key that ends a sentence', `the private_key: ${run(40)}.`, 'the private_key: [redacted].'],
];

for (const [name, logged, reported] of MASKED) {
  test(`masked: ${name}`, () => {
    assert.equal(redactText(logged), reported);
  });
}

// Lines with nothing secret in them. Each must come back byte-for-byte.
const UNCHANGED = [
  '',
  'INFO:     127.0.0.1:52344 - "GET /v1/health HTTP/1.1" 200 OK',
  'max_tokens=4096 prompt_tokens: 53 token_count=12',
  'invalid token: expired',
  'Failed to refresh token: connection refused',
  'NVAPI_KEY is not set',
  'api_key=None',
  '{"api_key": null, "token": "", "secret": false}',
  'Bearer authentication required',
  'WWW-Authenticate: Basic realm="nvhive"',
  `pulling manifest sha256:${hex(64)}`,
  'model xai-grok-2-latest via hf_hub_download',
  'task-abcdefghijkl disk-usage-report',
  'cache key: llama3',
  '    api_key = os.environ.get("NVAPI_KEY")',
  '    token = self._tokens[provider]',
  'http://127.0.0.1:3000/home/dashboard',
  '/mnt/data/home/cache',
  '/root/.nvh/logs/api-server.log',
  `C:${BS}Users${BS}Public${BS}Desktop`,
  '/Users/Shared/models',
  'ssh://git@github.com:22/org/repo.git',
  'PWD=/srv/nvhive',
  '/media/data/nvhive/logs',
  'signature: invalid',
  'Traceback (most recent call last):',

  // Ids and names that are long, mixed and not secret.
  `commit ${hex(40)}`,
  'request id 123e4567-e89b-12d3-a456-426614174000',
  'model llama3.1:8b-instruct-q4_K_M',
  'model nvidia/llama-3.1-nemotron-70b-instruct',
  `cache key: sha256-${hex(40)}.json`,
  'tokens: 4096',
  // A label followed by a word about the secret, not by the secret.
  'password: required',
  'Password: must be at least 8 characters',
  'api_key: missing',
  'api_key: not set',
  'secret: <not set>',
  'password: (hidden)',
  'invalid token: expired.',
  '(invalid token: expired)',
  'Client(api_key=None)',
  'api_key: ${OPENAI_API_KEY}',
  'error: argument --api-key: expected one argument',
  'Usage: nvh login --token <TOKEN>',
  '  --api-key  TEXT  The key to send',
  'use --token to authenticate',
  'install.sh: line 12: HIVE_API_KEY: unbound variable',
  'send it as `Authorization: Bearer <key>` or `X-Hive-API-Key: <key>`',
  'requests carry `Authorization: Bearer $HIVE_API_KEY` when that is set',
  'NVH_NETWORK_TESTS=1 GROQ_API_KEY=... python -m pytest',
  // The environment variable a config file names, with or without a default.
  '    api_key: ${LLM7_API_KEY:-anonymous}',
  '    api_key: ${NVIDIA_API_KEY:-${NIM_API_KEY}}',
  'curl -H "X-Hive-API-Key: ${HIVE_API_KEY:-}" http://127.0.0.1:8000/v1/health',
  // Code, as a traceback prints it.
  '    token = get_token()',
  '    token = auth_header[7:]',
  '    password = getpass.getpass("Password: ")',
  '    self._api_key = _resolve_api_key(spec, api_key, self._provider_name)',
  '_APPROVAL_SECRET = secrets.token_bytes(32)',
  "  return { Authorization: `Bearer ${key}`, 'X-Hive-API-Key': key };",
  'async def spy(name, *, confirmed=False, approval_token=None):',
  'def login(user: str, password: str) -> None:',
  'if token != expected_token:',
  '"password": {"type": "string"}',
  'WWW-Authenticate: Bearer error="invalid_token", error_description="expired"',
  // Paths and URLs that only look like a home, a key or a password.
  'INFO: 127.0.0.1:49464 - "GET /v1/setup/boot-preflight?home_dir=%2Fsrv%2Fnvhive HTTP/1.1" 200 OK',
  'http%3A%2F%2F127.0.0.1%3A3000%2Fhome%2Fdashboard',
  '%2Fmnt%2Fdata%2Fhome%2Fcache',
  'GET /x?path=%2FUsers%2FShared%2Fmodels',
  'C%3A%5CUsers%5CPublic%5CDesktop',
  '(/Users/Shared)',
  'gcc -I/usr/include -L/usr/lib',
  `C:${BS}repo${BS}task-abcdefghijkl`,
  '100%20task-abcdefghijkl',
  'redis://localhost:6379/0',
  'http://localhost:11434/api/tags',
];

for (const line of UNCHANGED) {
  test(`unchanged: ${JSON.stringify(line)}`, () => {
    assert.equal(redactText(line), line);
  });
}

test('the home directory the route knows is masked even when the usual shapes miss it', () => {
  const spaced = `C:${BS}Users${BS}John Smith`;
  assert.equal(redactText(`${spaced}${BS}nvh${BS}logs`, { homeDirs: [spaced] }), `~${BS}nvh${BS}logs`);
  assert.equal(redactText('C:/users/john smith/nvh', { homeDirs: [spaced] }), '~/nvh');
  assert.equal(redactText('/data/kiosk/.nvh and /data/kiosk', { homeDirs: ['/data/kiosk/'] }), '~/.nvh and ~');
  // A longer name that merely starts the same way is another account, not this home.
  assert.equal(redactText('/data/kiosk2/x', { homeDirs: ['/data/kiosk'] }), '/data/kiosk2/x');
});

test('a second volume mounted under the account name loses only that name', () => {
  const options = { homeDirs: ['/home/kiosk'] };
  assert.equal(redactText('/media/kiosk/data/nvhive/logs', options), '/media/[redacted]/data/nvhive/logs');
  assert.equal(redactText('NVH_HOME=/run/media/kiosk/ssd', options), 'NVH_HOME=/run/media/[redacted]/ssd');
  // Another volume, a longer name, a Windows home: nothing to mask.
  assert.equal(redactText('/media/kiosk2/x and /media/data/x', options), '/media/kiosk2/x and /media/data/x');
  assert.equal(redactText('/media/alice/x', { homeDirs: [`C:${BS}Users${BS}alice`] }), '/media/alice/x');
  const once = redactText('/media/kiosk/data', options);
  assert.equal(redactText(once, options), once);
});

test('a home with one part names no account and is left alone', () => {
  for (const home of ['/', 'C:\\', '/root', '', null, undefined]) {
    assert.equal(redactText('/root/.nvh and /var/log/x', { homeDirs: [home] }), '/root/.nvh and /var/log/x');
  }
});

test('redaction is idempotent', () => {
  const lines = [
    ...KEYS.map(([, key]) => `saw ${key} in api_key=${key}`),
    ...MASKED.map(([, logged]) => logged),
    ...UNCHANGED,
    // A key glued to a path, and a credential that only shows once the home is masked.
    `${OPENAI}/home/kiosk/x`,
    'token: C:/Users/alice/abc12345',
    `{api_key=${OPENAI}}`,
  ];
  for (const line of lines) {
    const once = redactText(line);
    assert.equal(redactText(once), once, line);
  }
});

test('no key survives in any spelling of the same line', () => {
  for (const [, key] of KEYS) {
    for (const line of [`api_key=${key}`, `"token": "${key}"`, `Authorization: Bearer ${key}`, `--key ${key}`]) {
      assert.ok(!redactText(line).includes(key), line);
    }
  }
});

test('redactDeep masks every string in a report and keeps its shape', () => {
  const report = {
    generatedAt: '2026-11-30T12:00:00.000Z',
    env: { nvhHome: '/home/kiosk/.nvh', nvhBin: null, nodeVersion: 'v22.11.0' },
    logs: [
      { source: 'api', path: '/home/kiosk/.nvh/logs/api-server.log', exists: true, sizeBytes: 42, lines: [`GROQ_API_KEY=${KEYS[5][1]}`, 'ready'] },
    ],
    doctor: {
      exitCode: 1,
      report: {
        checks: [{ id: 'storage', data: { layout: { home: `C:${BS}Users${BS}alice${BS}.nvh` }, free_gb: 25.9, ok: false } }],
        provider: { api_key: 'short', token: null, has_api_key: true, signing_key: hex(40), cache_key: 'llama3' },
      },
    },
  };
  assert.deepEqual(redactDeep(report), {
    generatedAt: '2026-11-30T12:00:00.000Z',
    env: { nvhHome: '~/.nvh', nvhBin: null, nodeVersion: 'v22.11.0' },
    logs: [
      { source: 'api', path: '~/.nvh/logs/api-server.log', exists: true, sizeBytes: 42, lines: ['GROQ_API_KEY=[redacted]', 'ready'] },
    ],
    doctor: {
      exitCode: 1,
      report: {
        checks: [{ id: 'storage', data: { layout: { home: `~${BS}.nvh` }, free_gb: 25.9, ok: false } }],
        provider: { api_key: '[redacted]', token: null, has_api_key: true, signing_key: '[redacted]', cache_key: 'llama3' },
      },
    },
  });
});

test('redactDeep is idempotent and leaves the input alone', () => {
  const input = { api_key: 'abc', paths: ['/home/kiosk/x'], nested: { note: 'password=hunter2' } };
  const copy = JSON.parse(JSON.stringify(input));
  const once = redactDeep(input, { homeDirs: ['/home/kiosk'] });
  assert.deepEqual(input, copy);
  assert.deepEqual(redactDeep(once, { homeDirs: ['/home/kiosk'] }), once);
  assert.deepEqual(once, { api_key: '[redacted]', paths: ['~/x'], nested: { note: 'password=[redacted]' } });
});

test('no key survives a colour code or an escape in front of it', () => {
  for (const [, key] of KEYS) {
    for (const line of [
      `${GREEN}${key}${RESET}`,
      `word${GREEN}${key}${RESET}`,
      `'${BS}x1b[0;32m${key}${BS}x1b[0m'`,
      `"${BS}u001b[32m${key}"`,
      `'first line${BS}n${key}'`,
      `"tab${BS}t${key}"`,
      `q=key%3D${key}`,
      `q=is%20${key}`,
    ]) {
      assert.ok(!redactText(line).includes(key), line);
    }
  }
});

test('a known home is masked in every spelling a log gives it', () => {
  const spaced = `C:${BS}Users${BS}John Smith`;
  const options = { homeDirs: ['/home/kiosk', spaced] };
  const lines = [
    // As the terminal coloured it, with and without a space before the code.
    `${GREEN}/home/kiosk/.nvh/venv/bin/nvh${RESET}`,
    `using${GREEN}/home/kiosk/.nvh${RESET}`,
    `${GREEN}${spaced}${BS}.nvh${RESET}`,
    // After an escape inside a string.
    `paths='a${BS}n/home/kiosk/x'`,
    `"a${BS}t${spaced.replaceAll(BS, BS + BS)}${BS}${BS}x"`,
    `"path":"${BS}/home${BS}/kiosk${BS}/.nvh"`,
    // Percent-encoded: %2F, %5C and %3A in both cases, and the space as %20 or +.
    '"GET /v1/setup/boot-preflight?home_dir=%2Fhome%2Fkiosk%2F.nvh HTTP/1.1"',
    '"GET /v1/setup/boot-preflight?home_dir=%2fhome%2fkiosk%2f.nvh HTTP/1.1"',
    '"GET /x?home_dir=C%3A%5CUsers%5CJohn%20Smith%5C.nvh HTTP/1.1"',
    '"GET /x?home_dir=c%3a%5cusers%5cjohn%20smith%5c.nvh HTTP/1.1"',
    '"GET /x?home_dir=C%3A%5CUsers%5CJohn+Smith%5C.nvh HTTP/1.1"',
    '"GET /x?home_dir=C:%5CUsers%5CJohn%20Smith HTTP/1.1"',
    '"GET /x?next=%252Fhome%252Fkiosk%252F.nvh HTTP/1.1"',
    '?p=%2Fmedia%2Fkiosk%2Fssd',
    // Mixed separators, and the Windows drive read through a mount.
    `C:${BS}Users/John Smith${BS}.nvh/logs`,
    '/c/Users/John Smith/nvh/logs',
    '/mnt/c/Users/John Smith/nvh',
    '/cygdrive/c/Users/John Smith/nvh',
    // Glued to a flag, or under some other root.
    'gcc -I/home/kiosk/.nvh/venv/include',
    `cl.exe -I${spaced}${BS}src`,
    '/host/home/kiosk/.nvh/x',
    'file://localhost/home/kiosk/x',
    `${BS}${BS}wsl$${BS}Ubuntu${BS}home${BS}kiosk${BS}.nvh`,
  ];
  for (const line of lines) {
    const once = redactText(line, options);
    assert.ok(!/kiosk|smith/i.test(once), `${line} -> ${once}`);
    assert.equal(redactText(once, options), once, line);
  }
});

test('a known home reads as ~ where it starts a path and loses only the name where it does not', () => {
  const spaced = `C:${BS}Users${BS}John Smith`;
  const options = { homeDirs: ['/home/kiosk', spaced] };
  const expect = (logged, reported) => assert.equal(redactText(logged, options), reported);
  expect('"GET /x?home_dir=%2Fhome%2Fkiosk%2F.nvh&mode=1 HTTP/1.1"', '"GET /x?home_dir=~%2F.nvh&mode=1 HTTP/1.1"');
  expect('"GET /x?home_dir=C%3A%5CUsers%5CJohn%20Smith%5C.nvh HTTP/1.1"', '"GET /x?home_dir=~%5C.nvh HTTP/1.1"');
  expect('"GET /x?home_dir=C%3A%5CUsers%5CJohn+Smith&mode=1 HTTP/1.1"', '"GET /x?home_dir=~&mode=1 HTTP/1.1"');
  expect('/c/Users/John Smith/nvh/logs', '~/nvh/logs');
  expect('/mnt/c/Users/John Smith/nvh', '~/nvh');
  expect('gcc -I/home/kiosk/.nvh/venv/include', 'gcc -I~/.nvh/venv/include');
  expect(`"path":"${BS}/home${BS}/kiosk${BS}/.nvh"`, `"path":"~${BS}/.nvh"`);
  // Not the home, so not `~`: the path keeps its shape and the name goes.
  expect('/host/home/kiosk/.nvh/x', '/host/home/[redacted]/.nvh/x');
  expect('file://localhost/home/kiosk/x', 'file://localhost/home/[redacted]/x');
  expect('?p=%2Fmedia%2Fkiosk%2Fssd', '?p=%2Fmedia%2F[redacted]%2Fssd');
  // Another account that merely starts the same way, encoded or not, is left alone.
  expect('?home_dir=%2Fhome%2Fkiosk2%2Fx', '?home_dir=~%2Fx');
  expect('/host/home/kiosk2/x', '/host/home/kiosk2/x');
  expect('/srv/home/kiosk.bak/x', '/srv/home/kiosk.bak/x');
});

test('redactDeep masks a coloured log line and an encoded page URL', () => {
  const report = {
    logs: [{ source: 'install', lines: [`  ${GREEN}Start now:${RESET} ${GREEN}nvh${RESET} or ${GREEN}/home/kiosk/.nvh/venv/bin/nvh${RESET}`] }],
    services: { api: { url: 'http://127.0.0.1:8000', body: `{${BS}"detail${BS}": ${BS}"password: hunter2${BS}"}` } },
    pageUrl: '/setup?home_dir=%2Fhome%2Fkiosk&hive_api_key=abc',
  };
  assert.deepEqual(redactDeep(report, { homeDirs: ['/home/kiosk'] }), {
    logs: [{ source: 'install', lines: ['  Start now: nvh or ~/.nvh/venv/bin/nvh'] }],
    services: { api: { url: 'http://127.0.0.1:8000', body: `{${BS}"detail${BS}": ${BS}"password: [redacted]${BS}"}` } },
    pageUrl: '/setup?home_dir=~&hive_api_key=[redacted]',
  });
});

// The route can hand over a whole 64 KB log tail as one line when the tail
// has no line break in it, and redaction runs on the server's event loop.
// Every line here took seconds before the patterns were bounded; each now
// takes a few milliseconds, and the bound is loose so a busy CI box passes.
test('a 64 KB line with no break in it is redacted in well under a second', () => {
  const options = { homeDirs: ['/home/kiosk', `C:${BS}Users${BS}alice`] };
  const size = 64 * 1024;
  const lines = [
    ['letters', run(size, 'a')],
    ['hex digits', hex(size)],
    ['slashes', run(size, '/')],
    ['backslashes', run(size, BS)],
    ['a drive and backslashes', `C:${run(size, BS)}`],
    ['one long URL password', `http://a:${run(size, 'b')}`],
    ['key= over and over', `${run(size, 'key=')}.`],
    ['an unclosed quoted value', `password: "${run(size, `${BS}"`)}`],
    ['a header name and spaces', `Authorization:${run(size, ' ')}`],
    ['the start of a JWT over and over', run(size, '-eyJ')],
    ['dashes', run(size, '-')],
  ];
  for (const [name, line] of lines) {
    const started = performance.now();
    redactText(line, options);
    redactDeep({ logs: [{ lines: [line] }] }, options);
    const elapsed = performance.now() - started;
    assert.ok(elapsed < 1500, `${name}: ${Math.round(elapsed)} ms`);
  }
  // Still the same line: nothing in a run of letters or slashes is a secret.
  assert.equal(redactText(run(size, 'a'), options), run(size, 'a'));
  assert.equal(redactText(run(size, '/'), options), run(size, '/'));
});
