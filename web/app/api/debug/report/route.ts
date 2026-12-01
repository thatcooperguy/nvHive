import { NextResponse } from 'next/server';
import { execFile } from 'node:child_process';
import { promises as fs } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import { nvhHome, nvhLogsDir, resolveNvhBinary } from '@/lib/nvh-bridge';
import { redactDeep, redactText } from '@/lib/redact';

/**
 * One-shot "tell me everything you can find out" diagnostic aggregator.
 *
 * The DebugReportButton in the WebUI fires this on click, then renders the
 * payload as a phone-readable report the user can photograph and share.
 *
 * Why this lives in Next.js: same reason as /api/services/* — the most
 * useful debug report is the one the user can generate WHEN THE API IS
 * DOWN. Hosting this on FastAPI would make it unreachable in the failure
 * case it's designed to diagnose.
 *
 * What it captures:
 *   - API health (HTTP + engine_initialized) on :8000
 *   - Ollama reachability on :11434
 *   - Last 30 lines of each known log file
 *   - `nvh status --deep --json` output (capped at 15s)
 *   - Environment: NVH_HOME, NVH_BIN, Node version, platform
 *
 * All capture steps run in parallel; total wall time is bounded by the
 * slowest probe (status --deep at 15s).
 *
 * Redaction: the report is pasted into issues, so every string in the
 * response goes through lib/redact.ts on the way out. API keys, tokens and
 * passwords become `[redacted]` and the home directory becomes `~` (so the
 * account name is not in any path); the rest is returned as captured.
 */

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

const execFileAsync = promisify(execFile);

const LOG_FILES = [
  { source: 'api', filename: 'api-server.log' },
  { source: 'webui', filename: 'webui-bootstrap.log' },
  { source: 'ollama', filename: 'ollama.log' },
  // 2026-06-10 audit: the rootless Ollama download/extract log bypasses
  // install.log entirely (install.sh `: >` resets + appends it), so an
  // Ollama install failure left no trace in the photographed report —
  // the install-log Traceback check stayed green while the root cause
  // sat in a file nothing read.
  { source: 'ollama-install', filename: 'ollama-install.log' },
  { source: 'install', filename: 'install.log' },
] as const;

interface LogTail {
  source: string;
  path: string;
  exists: boolean;
  sizeBytes: number;
  mtimeIso: string | null;
  lines: string[];
}

interface ServiceProbe {
  reachable: boolean;
  httpStatus: number | null;
  engineInitialized: boolean | null;
  body: string;
  error: string | null;
  elapsedMs: number;
}

interface DoctorResult {
  ran: boolean;
  format: 'json' | 'text' | 'error';
  binary: string;
  exitCode: number | null;
  report: unknown;
  stdout: string;
  stderr: string;
  elapsedMs: number;
}

// Binary resolution + path helpers live in @/lib/nvh-bridge so all three
// bridge routes (start-api, doctor, debug/report) share the same logic.
// The directory-vs-file bug surfaced on the real-rig debug report photo
// 2026-05-21 is fixed there.

// Default probe timeout: 8s — matches SystemConsole's PROBE_TIMEOUT_MS.
// Real-rig 2026-05-22 photo 4: API was genuinely healthy but the Debug
// Report's old 3-second timeout fired during the heavy-I/O window of a
// fresh-install model pull, generating the contradictory state where
// the SUMMARY said "API process is not listening" while the right-side
// service-control panel said "READY". The two probe surfaces must
// share the same tolerance — the SystemConsole's 8s was already
// tuned for cold-rig response times of ~5s.
async function probeService(url: string, timeoutMs = 8000): Promise<ServiceProbe> {
  const t0 = Date.now();
  try {
    const ctl = new AbortController();
    const tHandle = setTimeout(() => ctl.abort(), timeoutMs);
    const r = await fetch(url, { signal: ctl.signal, cache: 'no-store' });
    clearTimeout(tHandle);
    const body = await r.text();
    let engineInitialized: boolean | null = null;
    try {
      const parsed = JSON.parse(body) as { data?: { engine_initialized?: boolean } };
      if (typeof parsed?.data?.engine_initialized === 'boolean') {
        engineInitialized = parsed.data.engine_initialized;
      }
    } catch {
      /* body may not be JSON */
    }
    return {
      reachable: true,
      httpStatus: r.status,
      engineInitialized,
      body: body.slice(0, 400),
      error: null,
      elapsedMs: Date.now() - t0,
    };
  } catch (err) {
    return {
      reachable: false,
      httpStatus: null,
      engineInitialized: null,
      body: '',
      error: err instanceof Error ? err.message : String(err),
      elapsedMs: Date.now() - t0,
    };
  }
}

// Hard cap on how many bytes we ever read from a log file at once.
// 2026-05-22 audit (Agent D): the previous implementation called
// `fs.readFile(path)` which buffers the WHOLE file into memory before
// slicing the tail. install.log grows unbounded across re-runs (tee
// -a, no rotation), so on a user who has re-installed 10 times this
// is a 100MB+ read on every Debug Report click — blocks the Node
// event loop. 64KB of trailing data is plenty for "last 30 lines"
// even with very long log entries.
const LOG_TAIL_CAP_BYTES = 64 * 1024;

async function tailLog(source: string, filename: string, maxLines: number): Promise<LogTail> {
  const filePath = path.join(nvhLogsDir(), filename);
  let stat: Awaited<ReturnType<typeof fs.stat>> | null = null;
  try {
    stat = await fs.stat(filePath);
  } catch {
    return {
      source,
      path: filePath,
      exists: false,
      sizeBytes: 0,
      mtimeIso: null,
      lines: [],
    };
  }
  try {
    // Bounded read: open the file, seek to the last N bytes, read.
    // For files <= LOG_TAIL_CAP_BYTES this reads the whole file; for
    // bigger files we skip the head entirely. The slice-by-line at
    // the end is still cheap because we never load more than 64KB.
    let raw: string;
    if (stat.size <= LOG_TAIL_CAP_BYTES) {
      raw = await fs.readFile(filePath, 'utf8');
    } else {
      const fh = await fs.open(filePath, 'r');
      try {
        const buf = Buffer.alloc(LOG_TAIL_CAP_BYTES);
        const offset = stat.size - LOG_TAIL_CAP_BYTES;
        // 2026-06-10 audit: slice to bytesRead before toString. The old
        // code converted the whole pre-allocated buffer, so a log
        // truncated between stat and read (rotation / `: > file` resets)
        // yielded up to 64KB of NUL bytes in the report instead of lines.
        const { bytesRead } = await fh.read(buf, 0, LOG_TAIL_CAP_BYTES, offset);
        raw = buf.subarray(0, bytesRead).toString('utf8');
        // The first line in the buffer may be a partial line (we
        // started mid-line). Drop it so we only return complete lines.
        const nl = raw.indexOf('\n');
        if (nl !== -1) raw = raw.slice(nl + 1);
      } finally {
        await fh.close();
      }
    }
    const lines = raw.split('\n');
    if (lines.length > 0 && lines[lines.length - 1] === '') lines.pop();
    return {
      source,
      path: filePath,
      exists: true,
      sizeBytes: stat.size,
      mtimeIso: new Date(stat.mtimeMs).toISOString(),
      lines: lines.slice(-maxLines),
    };
  } catch {
    return {
      source,
      path: filePath,
      exists: true,
      sizeBytes: stat.size,
      mtimeIso: new Date(stat.mtimeMs).toISOString(),
      lines: [],
    };
  }
}

async function runDoctor(): Promise<DoctorResult> {
  const t0 = Date.now();
  const nvhBin = await resolveNvhBinary();
  try {
    const { stdout, stderr } = await execFileAsync(nvhBin, ['status', '--deep', '--json'], {
      timeout: 15_000,
      maxBuffer: 4 * 1024 * 1024,
      env: { ...process.env, NVH_HOME: nvhHome() },
    });
    let parsed: unknown = null;
    try {
      parsed = JSON.parse(stdout);
    } catch {
      return {
        ran: true,
        format: 'text',
        binary: nvhBin,
        exitCode: 0,
        report: null,
        stdout: maskedTail(stdout, 4000),
        stderr: maskedTail(stderr, 1000),
        elapsedMs: Date.now() - t0,
      };
    }
    return {
      ran: true,
      format: 'json',
      binary: nvhBin,
      exitCode: 0,
      report: parsed,
      stdout: '',
      stderr: maskedTail(stderr, 1000),
      elapsedMs: Date.now() - t0,
    };
  } catch (err) {
    const e = err as NodeJS.ErrnoException & {
      stdout?: string;
      stderr?: string;
      code?: number | string;
    };
    // `nvh status --deep --json` returns exit=1 when ANY check fails (e.g.
    // the "Environment: local / on-prem detected" check fails on cloud GPU
    // rigs). The JSON output is still there and useful. Parse it before
    // declaring the report unreadable. Real-rig photo 2026-05-22 hit
    // exactly this — exit=1 hid a perfectly readable report with 4
    // passing checks.
    if (e.stdout) {
      try {
        const parsed = JSON.parse(e.stdout) as unknown;
        return {
          ran: true,
          format: 'json',
          binary: nvhBin,
          exitCode: typeof e.code === 'number' ? e.code : null,
          report: parsed,
          stdout: '',
          stderr: maskedTail(e.stderr || '', 1000),
          elapsedMs: Date.now() - t0,
        };
      } catch {
        /* stdout wasn't JSON; fall through to error result below */
      }
    }
    return {
      ran: false,
      format: 'error',
      binary: nvhBin,
      exitCode: typeof e.code === 'number' ? e.code : null,
      report: null,
      stdout: maskedTail(e.stdout || '', 2000),
      stderr: maskedTail(e.stderr || e.message || '', 2000),
      elapsedMs: Date.now() - t0,
    };
  }
}

/**
 * Pattern-match the captured logs + probes to suggest likely root causes.
 * The user is showing a phone photo of a report — three line hints are way
 * more useful than 80 lines of raw log. Each hint is { match: bool, label,
 * suggestion } so the UI can render the green/red checks cleanly.
 */
function diagnose(
  apiProbe: ServiceProbe,
  ollamaProbe: ServiceProbe,
  logs: LogTail[],
): { label: string; hit: boolean; suggestion: string }[] {
  const apiLog = logs.find(l => l.source === 'api');
  const apiText = (apiLog?.lines || []).join('\n');
  const installLog = logs.find(l => l.source === 'install');
  const installText = (installLog?.lines || []).join('\n');
  const ollamaInstallLog = logs.find(l => l.source === 'ollama-install');
  const ollamaInstallText = (ollamaInstallLog?.lines || []).join('\n');

  const hints: { label: string; hit: boolean; suggestion: string }[] = [];

  hints.push({
    label: 'FastAPI reachable on :8000',
    hit: apiProbe.reachable && apiProbe.httpStatus === 200,
    suggestion: !apiProbe.reachable
      ? 'API process is not listening. Click [Restart API] in the System Console.'
      : apiProbe.httpStatus !== 200
        ? `API responding HTTP ${apiProbe.httpStatus}. Engine likely failed to initialize — see API log.`
        : '',
  });

  hints.push({
    label: 'Engine initialized',
    hit: apiProbe.engineInitialized === true,
    suggestion: apiProbe.engineInitialized === false
      ? 'API is up but engine_initialized is false. The engine is still warming OR crashed during init — check API log for tracebacks.'
      : apiProbe.engineInitialized === null && apiProbe.reachable
        ? 'API responding but /v1/health body does not include engine_initialized — possibly older nvh build.'
        : '',
  });

  hints.push({
    label: 'Ollama reachable on :11434',
    hit: ollamaProbe.reachable && ollamaProbe.httpStatus === 200,
    suggestion: ollamaProbe.reachable
      ? ''
      : 'Ollama daemon not responding. Wizard will fall back to cloud providers if configured. Run `nvh workstation --all -y` to install + start Ollama.',
  });

  hints.push({
    label: 'No ImportError in API log',
    hit: !/ImportError|ModuleNotFoundError/.test(apiText),
    suggestion: /ImportError|ModuleNotFoundError/.test(apiText)
      ? 'API failed to import a dependency. Run: `pip install -e .[serve,nvidia]` from the nvHive repo.'
      : '',
  });

  hints.push({
    label: 'No "Address already in use" in API log',
    hit: !/Address already in use|address already in use|EADDRINUSE/.test(apiText),
    suggestion: /Address already in use|address already in use|EADDRINUSE/.test(apiText)
      ? 'Port 8000 is held by another process. Re-run install with NVH_PORT_CONFLICT_KILL_FOREIGN=1 or stop the conflicting process.'
      : '',
  });

  hints.push({
    label: 'No FATAL/Traceback in install log',
    hit: !/Traceback|FATAL|fatal error/.test(installText),
    suggestion: /Traceback|FATAL|fatal error/.test(installText)
      ? 'Install captured an error. Open the System Console → Install tab for the full trace.'
      : '',
  });

  // 2026-06-10 audit: Ollama download/extract failures land ONLY in
  // ollama-install.log, so without this check the report's headline
  // rootless-install failure surfaced as nothing but the secondary
  // "Ollama reachable" miss.
  const ollamaInstallFailed = /download failed|extraction failed|curl: \(\d+\)|Traceback/i.test(
    ollamaInstallText,
  );
  hints.push({
    label: 'No failures in Ollama setup log',
    hit: !ollamaInstallFailed,
    suggestion: ollamaInstallFailed
      ? 'The rootless Ollama download/extract failed during install. Open the System Console → Ollama setup tab for the underlying curl/extract error.'
      : '',
  });

  return hints;
}

export async function GET() {
  // 127.0.0.1, not localhost: Node resolves localhost to ::1 first on Windows
  // 11 while both services bind IPv4 loopback.
  const apiUrl = 'http://127.0.0.1:8000/v1/health';
  const ollamaUrl = 'http://127.0.0.1:11434/api/tags';

  // Fire every probe in parallel — total wall time ≈ slowest single probe.
  const [apiProbe, ollamaProbe, doctor, ...logs] = await Promise.all([
    probeService(apiUrl),
    probeService(ollamaUrl),
    runDoctor(),
    ...LOG_FILES.map(({ source, filename }) => tailLog(source, filename, 30)),
  ]);

  // The hints are matched on the raw lines; only what leaves the server is masked.
  const diagnostics = diagnose(apiProbe, ollamaProbe, logs);

  const report = {
    generatedAt: new Date().toISOString(),
    env: {
      nvhHome: nvhHome(),
      nvhBin: process.env.NVH_BIN || null,
      nvhLogs: nvhLogsDir(),
      nodeVersion: process.version,
      platform: `${os.platform()} ${os.release()} ${os.arch()}`,
    },
    services: {
      api: { url: apiUrl, ...apiProbe },
      ollama: { url: ollamaUrl, ...ollamaProbe },
    },
    logs,
    doctor,
    diagnostics,
  };

  // One pass over the whole payload, so a field added later is masked too:
  // log lines, command output, paths and env values alike.
  return NextResponse.json(redactDeep(report, { homeDirs: knownHomeDirs() }));
}

/**
 * The last `keep` characters of a command's output, masked before the cut.
 *
 * Cutting first left a tail that could begin inside a home path or a key
 * (`sers\alice\.nvh\...`, `k-<the rest of the key>`): a fragment no rule
 * in lib/redact.ts recognises, so the account name or the key body stayed
 * in the report. The masking runs over a window of LOG_TAIL_CAP_BYTES and
 * the cut comes after it. The window is itself a cut, so its partial first
 * line goes first, as `tailLog` does for log files: masking can shrink the
 * window below `keep` (colour codes, one long masked value), and the last
 * slice then removes nothing.
 */
function maskedTail(text: string, keep: number): string {
  let window = text.slice(-LOG_TAIL_CAP_BYTES);
  if (window.length < text.length) {
    // Only when something follows it: a window that is one long line keeps
    // that line, with or without its line ending, instead of going empty.
    const rest = window.slice(window.indexOf('\n') + 1);
    if (rest.trim()) window = rest;
  }
  return redactText(window, { homeDirs: knownHomeDirs() }).slice(-keep);
}

/** The home directories this process can name, for lib/redact.ts to show as `~`. */
function knownHomeDirs(): (string | undefined)[] {
  let home: string | undefined;
  try {
    home = os.homedir();
  } catch {
    /* no passwd entry and no HOME: the path-shape rules still apply */
  }
  return [home, process.env.HOME, process.env.USERPROFILE];
}
