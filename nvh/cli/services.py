"""Service-pipeline orchestration helpers and the ``nvh services`` command.

nvHive runs three local services that have a strict startup order:

1. **Ollama** (:11434) — the local LLM daemon. No dependencies.
2. **API** (``nvh serve``, default :8000) — depends on Ollama for engine init.
3. **WebUI** (Next.js, default :3000) — depends on the API for data.

Until 2026-05-21 the order was implicit, scattered across ``install.sh``,
``nvh webui``, and the user's muscle memory. This module centralizes the
contract:

  * Module-level health probes (importable + testable) — ``ollama_healthy``,
    ``api_healthy``, ``webui_port_listening``.
  * Module-level stale-process kill helper — ``kill_stale_api`` (extracted
    from the inline closure that PR #65 added to ``webui()``).
  * Pipeline orchestration — ``service_status_table``, ``start_pipeline``,
    ``restart_pipeline``.
  * ``nvh services`` typer subapp — status / start / restart / stop.

See ``docs/MAINTAINERS.md`` for the dependency graph, the env knobs that
tune the gates, and how ``nvh services`` interacts with ``nvh webui``.
"""

from __future__ import annotations

import ipaddress
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from dataclasses import dataclass, field
from typing import Any

# These constants describe the contract — keep them in lock-step with
# ``docs/MAINTAINERS.md`` (the release-hardening test enforces this).
OLLAMA_PORT = 11434
API_PORT_DEFAULT = 8000
WEBUI_PORT_DEFAULT = 3000

OLLAMA_HEALTH_PATH = "/api/tags"
API_HEALTH_PATH = "/v1/health"

# The WebUI binds loopback unless the operator asks for more, like
# ``nvh serve`` and ``nvh mcp``: its Next.js server proxies /api/* to the
# API on this machine (web/next.config.js), so a wider bind hands an
# open-mode API to the network.
WEBUI_HOST_DEFAULT = "127.0.0.1"


def webui_bind_host(explicit: str | None = None) -> str:
    """The interface the WebUI binds: ``--host`` when given, else ``NVH_WEBUI_HOST``, else loopback.

    ``localhost`` is read as 127.0.0.1: Node resolves the name to ::1 first
    on Windows 11, and the probes below (like the API) are on IPv4 loopback.
    """
    host = (explicit or "").strip() or os.environ.get("NVH_WEBUI_HOST", "").strip() or WEBUI_HOST_DEFAULT
    return WEBUI_HOST_DEFAULT if host.lower() == "localhost" else host


def webui_local_host(bind_host: str | None = None) -> str:
    """The address a probe or a browser on this machine reaches the WebUI at.

    A wildcard bind answers on loopback, a specific interface only on
    itself. Never ``localhost``: a server bound to 127.0.0.1 does not answer
    on ::1, which is where that name can resolve first.
    """
    host = webui_bind_host(bind_host)
    if host == "0.0.0.0":
        return WEBUI_HOST_DEFAULT
    if host == "::":
        return "::1"
    return host


def webui_url(port: int, bind_host: str | None = None, *, alias: str | None = None) -> str:
    """The WebUI's chat home as this machine opens it; setup lives under it at ``/setup``.

    ``alias`` is a hosts-file name for 127.0.0.1 (``nvhive``), so it is used
    only when the server answers there.
    """
    host = webui_local_host(bind_host)
    if alias and host == WEBUI_HOST_DEFAULT:
        host = alias
    elif ":" in host:
        host = f"[{host}]"
    return f"http://{host}" if port == 80 else f"http://{host}:{port}"


def webui_server_command(npm: str, *, dev: bool, host: str, port: int) -> list[str]:
    """``npm run start|dev -- -H <host> -p <port>``.

    The host is always passed: left to itself Next.js binds every interface.
    """
    return [npm, "run", "dev" if dev else "start", "--", "-H", host, "-p", str(port)]


def webui_exposure_warning(bind_host: str, port: int) -> str | None:
    """One line to print when the WebUI is bound beyond loopback; ``None`` on loopback."""
    try:
        if ipaddress.ip_address(bind_host).is_loopback:
            return None
    except ValueError:
        pass  # a hostname: nothing here can vouch for where it points
    return (
        f"WebUI bound to {bind_host}: it proxies /api/* to the API on this machine, so anything "
        f"on the network can reach an open-mode API (no HIVE_API_KEY) through port {port}. "
        "Set HIVE_API_KEY first, or bind to 127.0.0.1."
    )


def _webui_bind_note(port: int) -> str:
    """The state file in which a running ``nvh webui`` says where it answers on ``port``."""
    from nvh.integrations.workspace.storage import storage_layout

    layout = storage_layout()
    state_dir = getattr(layout, "state_dir", None) or os.path.join(str(layout.home), "state")
    return os.path.join(str(state_dir), f"webui-{port}.host")


def note_webui_bind(port: int, bind_host: str) -> None:
    """Leave a note saying where the WebUI on ``port`` answers, for ``nvh services`` in another shell.

    ``--host`` exists only inside the ``nvh webui`` process and
    ``NVH_WEBUI_HOST`` only in the shell that set it, so nothing else can
    tell which interface a running WebUI took. Only a bind that does not
    answer on IPv4 loopback needs the note; any other start clears a stale
    one. Best-effort: a home that cannot be written goes without.
    """
    host = webui_local_host(bind_host)
    try:
        path = _webui_bind_note(port)
        if host == WEBUI_HOST_DEFAULT:
            if os.path.exists(path):
                os.remove(path)
            return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(host + "\n")
    except OSError:
        pass


def noted_webui_host(port: int) -> str | None:
    """Where the note says the WebUI on ``port`` answers; ``None`` without a usable note."""
    try:
        with open(_webui_bind_note(port), encoding="utf-8") as fh:
            host = fh.read(256).strip()
    except (OSError, ValueError):
        return None
    # The note goes on to a probe and into a URL, so only something shaped
    # like a host is taken from it.
    return host if host and all(ch.isalnum() or ch in ".-:%" for ch in host) else None


def forget_webui_bind(port: int, bind_host: str) -> None:
    """Drop the note when that WebUI exits. A note a later WebUI wrote is left alone."""
    try:
        if noted_webui_host(port) == webui_local_host(bind_host):
            os.remove(_webui_bind_note(port))
    except OSError:
        pass


def _env_int(name: str, default: int) -> int:
    """Read an int from the environment, falling back gracefully."""
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


def ollama_boot_timeout() -> int:
    """How long to wait for Ollama to bind :11434.

    Matches the ``NVH_OLLAMA_BOOT_TIMEOUT`` knob honoured by
    ``install.sh``'s ``start_ollama_with_health_wait``.
    """
    return _env_int("NVH_OLLAMA_BOOT_TIMEOUT", 15)


def api_boot_timeout() -> int:
    """How long to wait for the API ``/v1/health`` to return engine-ready.

    Cold-import time for FastAPI + the nvHive providers on a fresh cloud
    VM is 10-15s; 20s gives a small safety margin without dragging out
    boot on a healthy rig. Overridable via ``NVH_API_BOOT_TIMEOUT``.
    """
    return _env_int("NVH_API_BOOT_TIMEOUT", 20)


def webui_boot_timeout(first_run: bool = False) -> int:
    """How long to wait for the WebUI port to start listening.

    ``npm run start`` cold-boots Next.js in 5-15s; ``npm run dev`` can
    take 30s+ on a fresh checkout. 30s is the conservative default.

    ``first_run=True`` (2026-06-10 audit): when no web/ checkout has
    node_modules + a completed build, the spawned ``nvh webui`` child
    runs npm install + ``next build`` first — minutes, not seconds.
    The flat 30s gate deterministically reported failure while the
    detached build kept going and bound the port later, contradicting
    the error the user was just shown. First runs get 600s. An
    explicit NVH_WEBUI_BOOT_TIMEOUT still overrides both cases.
    """
    return _env_int("NVH_WEBUI_BOOT_TIMEOUT", 600 if first_run else 30)


# ---------------------------------------------------------------------------
# Low-level health probes — these are the *only* signals nvh services trusts.
# Each returns (is_healthy, human_reason) so callers can render status tables.
# ---------------------------------------------------------------------------


def port_listening(port: int, host: str = "127.0.0.1", timeout: float = 0.5) -> bool:
    """Return True if something is accepting TCP connections on ``port``.

    Cheap; safe to call repeatedly. Used as the WebUI health probe (a
    Next.js production server's ``/`` is too expensive to GET — it
    streams the homepage) and as a fast pre-check before a real HTTP
    health probe.
    """
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def ollama_healthy(
    port: int = OLLAMA_PORT, timeout: float = 2.0
) -> tuple[bool, str]:
    """Probe ``http://localhost:<port>/api/tags`` for an Ollama daemon.

    Healthy means: HTTP 200 with a JSON body containing a ``models`` list
    (the field is always present even when empty). Returns ``(False,
    reason)`` so the status table can show *why* a probe failed.
    """
    url = f"http://127.0.0.1:{port}{OLLAMA_HEALTH_PATH}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status != 200:
                return False, f"HTTP {resp.status}"
            body = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError) as exc:
        return False, f"unreachable ({exc})"
    except ValueError:
        return False, "non-JSON response"
    models = body.get("models")
    if not isinstance(models, list):
        return False, "missing models[]"
    return True, f"{len(models)} models"


def api_healthy(
    port: int = API_PORT_DEFAULT, timeout: float = 2.0
) -> tuple[bool, str]:
    """Probe ``http://localhost:<port>/v1/health`` for a healthy API server.

    Healthy means: HTTP 200, response envelope ``status: success``, AND
    ``data.engine_initialized: true``. This is the same invariant the
    WebUI's ``ApiHealthBanner`` uses (and the same one PR #65 introduced
    in ``nvh webui``'s closure — extracted to module level here so
    ``nvh services`` and the test suite can call it directly).
    """
    url = f"http://127.0.0.1:{port}{API_HEALTH_PATH}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status != 200:
                return False, f"HTTP {resp.status}"
            body = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError) as exc:
        return False, f"unreachable ({exc})"
    except ValueError:
        return False, "non-JSON response"
    if body.get("status") != "success":
        return False, f"status={body.get('status')!r}"
    data = body.get("data") or {}
    if not data.get("engine_initialized"):
        return False, "engine_not_initialized"
    return True, "engine_initialized"


def webui_port_listening(port: int = WEBUI_PORT_DEFAULT) -> tuple[bool, str]:
    """TCP-only probe for the WebUI port.

    A full HTTP GET on Next.js' ``/`` route would either hit the
    streaming homepage (slow) or 404 on a route that isn't yet built —
    neither is a good "is it up" signal. The port being LISTEN is the
    de-facto contract. Probed where the WebUI binds (``webui_local_host``).
    """
    if port_listening(port, host=webui_local_host()):
        return True, "listening"
    return False, "no listener"


def webui_listening_host(port: int = WEBUI_PORT_DEFAULT) -> str | None:
    """The address on this machine where a WebUI answers on ``port``; ``None`` when none does.

    ``nvh webui --host <interface>`` binds in its own process, and
    ``NVH_WEBUI_HOST`` may be set in a different shell, so this shell's
    setting alone cannot say where a running WebUI is. Status, stop, restart
    and the start guard ask here. Tried in order: where this shell would
    bind it, IPv4 loopback, then where the running WebUI's own note says it
    is (``note_webui_bind``).

    Deliberately not "any listener on this port, on any interface": a VPN
    or reverse proxy that forwards the same port number to a loopback WebUI
    holds exactly that while the WebUI is down.
    """
    candidates = dict.fromkeys((webui_local_host(), WEBUI_HOST_DEFAULT))
    for host in candidates:
        if port_listening(port, host=host):
            return host
    noted = noted_webui_host(port)
    if noted and noted not in candidates and port_listening(port, host=noted):
        return noted
    return None


def wizard_smoke_test(
    api_port: int = API_PORT_DEFAULT, timeout: float = 90.0
) -> tuple[bool, str]:
    """Final end-to-end sanity check: can the Wizard actually answer?

    The hardening cycle has covered install / boot / probe / recover.
    The last "land on a broken state" failure mode is: Ollama up, API
    up, WebUI up — but no model loaded, OR the Wizard endpoint errors,
    OR no provider configured. The user lands on the WebUI thinking
    everything works, types "hi", gets a confusing error, and we lose
    them.

    This helper closes the loop by POSTing to /v1/wizard/chat and
    reading the response's ``mode`` field to distinguish three states:

      - HTTP 200, mode="llm"               → (True,  "ok: llm")
      - HTTP 200, mode="deterministic*"    → (True,  "degraded: deterministic (no LLM); <reason>")
      - HTTP 200 with empty answer         → (False, "wizard returned empty answer")
      - HTTP 4xx/5xx                       → (False, "HTTP <code>")
      - Timeout / connection error         → (False, "<reason>")

    The "degraded" state is the load-bearing fix from the 2026-05-22
    audit: the previous code treated mode="deterministic" as success
    because the response had a non-empty answer — but the deterministic
    fallback ALWAYS returns canned "open Setup" text, even when no LLM
    is loaded. Surfacing degraded explicitly tells the user "Wizard
    works but no local LLM" instead of greenlighting a hollow stack.

    The browser-open decision treats degraded as still-acceptable
    (Wizard returns SOMETHING; user can keep working while they sort
    out the LLM); the Live table shows yellow with the fallback_reason
    so the user knows what's missing.

    Default timeout 90s: cold first-run on slow ephemeral disks can
    spend 30-60s warming Python imports + the deterministic-fallback's
    diagnostics/catalog/receipts pass before the first response.
    Subsequent calls run in <1s.
    """
    url = f"http://127.0.0.1:{api_port}/v1/wizard/chat"
    payload = json.dumps({"question": "hi", "history": []}).encode("utf-8")
    headers = {"content-type": "application/json"}
    # 2026-06-10 audit: /v1/wizard/chat is auth-gated (require_auth in
    # nvh/api/server.py reads HIVE_API_KEY from the environment only,
    # and accepts either `Authorization: Bearer` or `X-Hive-API-Key`).
    # start_api spawns `nvh serve` with env=os.environ.copy(), so when
    # the user exported the key the API enforces it — and this probe
    # runs in the very process that HAS the key. Attach it; without
    # this, every keyed config hard-failed bring-up with HTTP 401.
    api_key = os.environ.get("HIVE_API_KEY")
    if api_key:
        headers["X-Hive-API-Key"] = api_key
    req = urllib.request.Request(
        url,
        data=payload,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False, f"HTTP {resp.status}"
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            # Spell out the fix instead of a bare "HTTP 401" — the
            # server wants a key this process didn't have (or had a
            # stale one for).
            return False, (
                "API requires auth (HTTP 401); set HIVE_API_KEY in the "
                "environment running `nvh services start` so the smoke "
                "test can authenticate"
            )
        return False, f"HTTP {exc.code}"
    except (urllib.error.URLError, OSError) as exc:
        return False, f"unreachable ({exc})"
    except ValueError:
        return False, "non-JSON response"
    # Response envelope: {status: "success", data: {answer, mode,
    # fallback_reason?, ...}}
    data = body.get("data") or body  # accept either wrapped or flat
    answer = (data.get("answer") or "").strip()
    mode = data.get("mode") or "unknown"
    fallback_reason = data.get("fallback_reason") or ""
    if not answer:
        return False, "wizard returned empty answer"
    # mode="llm" is the only "fully healthy" path. Everything else
    # (deterministic / deterministic-stream-fallback / unknown) means
    # the Wizard answered but NOT via an actual LLM call — that's
    # degraded, not healthy.
    if mode == "llm":
        return True, f"ok: {mode}"
    detail = f"degraded: {mode} (no LLM)"
    if fallback_reason:
        # Cap fallback_reason to keep the status row tidy.
        detail += f" — {fallback_reason[:80]}"
    return True, detail


# ---------------------------------------------------------------------------
# Stale-process recovery — extracted from PR #65's ``_kill_stale_api`` closure.
# ---------------------------------------------------------------------------


def pids_listening_on_port(port: int) -> list[int]:
    """Best-effort: pids of processes LISTENing on ``port``.

    Added 2026-06-10 audit: minimal Ubuntu/Debian cloud images ship
    neither ``fuser`` (psmisc) nor ``lsof``, which made kill_stale_port
    a silent no-op on exactly the rented-GPU rigs nvHive targets. On
    Linux this walks /proc directly (no external tools): the LISTEN
    rows of /proc/net/tcp{,6} give the socket inode for the port, and
    /proc/<pid>/fd symlinks map inodes back to pids. Elsewhere it
    shells out to ``lsof`` (always present on macOS). Returns [] when
    nothing is found or the lookup isn't possible — callers treat
    this as best-effort, same as the kill helpers themselves.
    """
    pids: list[int] = []
    if sys.platform.startswith("linux"):
        inodes: set[str] = set()
        for proc_file in ("/proc/net/tcp", "/proc/net/tcp6"):
            try:
                with open(proc_file, encoding="ascii", errors="replace") as fh:
                    rows = fh.read().splitlines()[1:]
            except OSError:
                continue
            for row in rows:
                fields = row.split()
                if len(fields) < 10:
                    continue
                # fields: sl local_address rem_address st ... inode
                # st 0A == TCP_LISTEN; local port is hex after the ':'.
                if fields[3] != "0A":
                    continue
                try:
                    if int(fields[1].rsplit(":", 1)[1], 16) != port:
                        continue
                except (IndexError, ValueError):
                    continue
                inodes.add(fields[9])
        if inodes:
            targets = {f"socket:[{inode}]" for inode in inodes}
            try:
                entries = os.listdir("/proc")
            except OSError:
                entries = []
            for entry in entries:
                if not entry.isdigit():
                    continue
                fd_dir = f"/proc/{entry}/fd"
                try:
                    fds = os.listdir(fd_dir)
                except OSError:
                    continue  # permission denied / process exited
                for fd in fds:
                    try:
                        if os.readlink(os.path.join(fd_dir, fd)) in targets:
                            pids.append(int(entry))
                            break
                    except OSError:
                        continue
    else:
        try:
            out = subprocess.run(
                ["lsof", "-nP", "-iTCP:" + str(port), "-sTCP:LISTEN", "-t"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            pids.extend(int(p) for p in out.stdout.split() if p.isdigit())
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
    return pids


def _terminate_pids(pids: list[int]) -> None:
    """SIGTERM each pid, swallowing already-gone/permission errors."""
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def kill_stale_api(port: int = API_PORT_DEFAULT) -> None:
    """Best-effort: free ``port`` by killing whatever's listening.

    Linux uses ``fuser -k`` (cleanest). macOS uses ``lsof -t`` + ``kill -TERM``
    (the canonical mac path since fuser doesn't ship there). Both are
    best-effort — if neither tool is available the new spawn just fails
    to bind and the user sees the error in the API log.

    Originally added inline in ``nvh webui`` by PR #65; promoted here so
    ``nvh services restart`` and the test suite can call it.

    pkill regex tightened 2026-05-22 audit (Agent D): previous form
    ``"nvh serve.*<port>"`` matched any process whose cmdline contained
    "nvh serve" followed by the port number ANYWHERE — including
    ``--port 80001 --log-port 8000`` which would falsely match port
    8000. Anchored form ``"-port[ =]<port>(\\s|$)"`` matches only the
    actual --port argument the spawn supplied.

    Regex widened 2026-06-10 audit: ``_nvh_binary`` can spawn the API
    as ``python3 -m nvh.cli.main serve --port N`` (nvh not on PATH),
    whose cmdline lacks the literal "nvh serve" — the old pattern
    never matched that form. The ``(nvh|nvh\\.cli\\.main) serve``
    alternation covers both spawn shapes, keeping the anchored --port
    tail. A dependency-free /proc fallback (pids_listening_on_port)
    backs up both tools on minimal images that ship neither.
    """
    for cmd in (
        ["fuser", "-k", f"{port}/tcp"],
        ["pkill", "-f", rf"(nvh|nvh\.cli\.main) serve.*--port[= ]{port}(\s|$)"],
    ):
        try:
            subprocess.run(cmd, capture_output=True, timeout=5, check=False)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
    if sys.platform == "darwin":
        try:
            out = subprocess.run(
                ["lsof", "-nP", "-iTCP:" + str(port), "-sTCP:LISTEN", "-t"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            for pid in out.stdout.split():
                try:
                    subprocess.run(
                        ["kill", "-TERM", pid], capture_output=True, timeout=2
                    )
                except subprocess.TimeoutExpired:
                    pass
        except FileNotFoundError:
            pass
    elif port_listening(port):
        # 2026-06-10 audit: fuser/pkill absent or ineffective (minimal
        # images, python -m cmdline shapes) — dependency-free /proc walk.
        _terminate_pids(pids_listening_on_port(port))
    time.sleep(0.5)


def kill_stale_port(port: int) -> None:
    """Generic version of ``kill_stale_api`` for any port.

    Used by ``nvh services restart``/``stop`` to take down Ollama and
    the WebUI along with the API. Mirrors the same Linux/macOS branches.

    2026-06-10 audit: the only Linux mechanism used to be ``fuser -k``,
    which ships in psmisc — absent from minimal Ubuntu/Debian cloud
    images. There this function was a silent no-op: ``nvh services
    stop`` printed "stopped" while the WebUI kept running, and
    start_ollama's wedged-daemon recovery never freed :11434. The
    dependency-free /proc walk (pids_listening_on_port) now backs up
    the fuser attempt, mirroring kill_stale_api's multi-strategy shape
    — by pid-by-port lookup rather than a cmdline regex, since the
    processes on these ports (next-server, ollama) have no stable
    cmdline to anchor on.
    """
    for cmd in (["fuser", "-k", f"{port}/tcp"],):
        try:
            subprocess.run(cmd, capture_output=True, timeout=5, check=False)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
    if sys.platform == "darwin":
        try:
            out = subprocess.run(
                ["lsof", "-nP", "-iTCP:" + str(port), "-sTCP:LISTEN", "-t"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            for pid in out.stdout.split():
                try:
                    subprocess.run(
                        ["kill", "-TERM", pid], capture_output=True, timeout=2
                    )
                except subprocess.TimeoutExpired:
                    pass
        except FileNotFoundError:
            pass
    else:
        # fuser missing or ineffective — fall back to the /proc walk. Not
        # gated on a 127.0.0.1 probe: a WebUI bound to one interface
        # (`nvh webui --host 192.168.1.20`) does not answer there.
        _terminate_pids(pids_listening_on_port(port))
    time.sleep(0.5)


# ---------------------------------------------------------------------------
# Aggregate status — what ``nvh services`` (and `nvh services status`) prints.
# ---------------------------------------------------------------------------


@dataclass
class ServiceState:
    """One row in the ``nvh services`` status table."""

    name: str
    port: int
    running: bool
    healthy: bool
    detail: str

    @property
    def status_label(self) -> str:
        if not self.running:
            return "not running"
        if not self.healthy:
            return "unhealthy"
        return "running"

    @property
    def suggested_action(self) -> str:
        if not self.running:
            return "start"
        if not self.healthy:
            return "restart"
        return "leave"


@dataclass
class ServicesSnapshot:
    """All three services at one moment in time."""

    ollama: ServiceState
    api: ServiceState
    webui: ServiceState

    def as_list(self) -> list[ServiceState]:
        return [self.ollama, self.api, self.webui]

    def all_healthy(self) -> bool:
        return all(s.healthy for s in self.as_list())


def snapshot(
    api_port: int = API_PORT_DEFAULT,
    webui_port: int = WEBUI_PORT_DEFAULT,
    *,
    ollama_models: list[str] | None = None,
) -> ServicesSnapshot:
    """Probe all three services concurrently-cheap and return a snapshot.

    ``ollama_models`` is a tag list the caller already fetched from
    ``/api/tags``; when given, the Ollama port and health probes are skipped.
    """
    if ollama_models is not None:
        ollama_running = ollama_ok = True
        ollama_detail = f"{OLLAMA_HEALTH_PATH} 200 ({len(ollama_models)} models)"
    elif port_listening(OLLAMA_PORT):
        ollama_running = True
        ollama_ok, ollama_reason = ollama_healthy(OLLAMA_PORT)
        ollama_detail = (
            f"{OLLAMA_HEALTH_PATH} 200 ({ollama_reason})"
            if ollama_ok
            else f"{OLLAMA_HEALTH_PATH} {ollama_reason}"
        )
    else:
        ollama_running = ollama_ok = False
        ollama_detail = "no listener on 11434"

    api_running = port_listening(api_port)
    if api_running:
        api_ok, api_reason = api_healthy(api_port)
        api_detail = (
            f"{API_HEALTH_PATH} 200 ({api_reason})"
            if api_ok
            else f"{API_HEALTH_PATH} {api_reason}"
        )
    else:
        api_ok = False
        api_detail = f"no listener on {api_port}"

    # Wherever it answers, not only where this shell's NVH_WEBUI_HOST points.
    webui_running = webui_listening_host(webui_port) is not None
    webui_ok = webui_running
    webui_detail = "listening" if webui_running else f"no listener on {webui_port}"

    return ServicesSnapshot(
        ollama=ServiceState(
            name="Ollama",
            port=OLLAMA_PORT,
            running=ollama_running,
            healthy=ollama_ok,
            detail=ollama_detail,
        ),
        api=ServiceState(
            name="API",
            port=api_port,
            running=api_running,
            healthy=api_ok,
            detail=api_detail,
        ),
        webui=ServiceState(
            name="WebUI",
            port=webui_port,
            running=webui_running,
            healthy=webui_ok,
            detail=webui_detail,
        ),
    )


# ---------------------------------------------------------------------------
# Pipeline boot — start Ollama, then API, then WebUI, with health gates.
# Each step writes to ``nvh services`` log and uses the same env knobs as
# install.sh so the user only has to learn one set of timeouts.
# ---------------------------------------------------------------------------


@dataclass
class StartResult:
    """Outcome of ``start_pipeline`` — used by tests + the CLI command."""

    started: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: str | None = None
    reason: str = ""
    # Path of the log file the failed step was writing to (if any) +
    # the last N lines of its content. Populated on failure so the
    # CLI can show the user the actual error without making them
    # hunt for the log path. Added 2026-05-22 — every previously-
    # failed retest cycle was a user squinting at
    # "did not become healthy in 20s" with no further context.
    log_path: str | None = None
    log_tail: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.failed is None


def read_log_tail(log_path: str | None, lines: int = 25) -> list[str]:
    """Return the last N lines of a log file, or empty if unreadable.

    Used by ``start_pipeline`` to attach failure context to its
    ``StartResult``. Reads the whole file (log_dir files are small
    enough — Ollama/API/WebUI each rotate at the install.sh level,
    not here) and slices the tail. Errors return empty list so the
    caller never crashes on a missing/permission-denied log.
    """
    if not log_path:
        return []
    try:
        with open(log_path, encoding="utf-8", errors="replace") as fh:
            return fh.read().splitlines()[-lines:]
    except OSError:
        return []


def _wait_for(
    probe: Any,
    timeout_s: int,
    poll_every: float = 0.5,
) -> tuple[bool, str]:
    """Generic polling loop: call ``probe()`` until it returns ``(True, _)``."""
    deadline = time.monotonic() + timeout_s
    last_reason = "timed out"
    while time.monotonic() < deadline:
        ok, reason = probe()
        if ok:
            return True, reason
        last_reason = reason
        time.sleep(poll_every)
    return False, last_reason


def _ollama_binary() -> str | None:
    """Locate the ollama binary, preferring the rootless install location.

    Resolution order (same defensive layering as nvh-bridge.ts's
    resolveNvhBinary, hardened 2026-05-22 after a real-rig install
    failed because the subprocess didn't inherit PATH cleanly;
    fallback paths corrected 2026-06-10 audit — install.sh's DEFAULT
    home is ~/.nvh, while ~/nvhive is the persistent-mount
    auto-detect home, so both must be checked):

      1. NVH_OLLAMA_BIN env var (explicit file override)
      2. $NVH_BIN/ollama                (install.sh's canonical location)
      3. $NVH_HOME/bin/ollama           (when NVH_BIN isn't exported)
      4. ~/nvhive/bin/ollama            (persistent-mount install path)
      5. ~/.nvh/bin/ollama              (install.sh's default home)
      6. shutil.which("ollama")         (PATH lookup, last resort)
    """
    explicit = os.environ.get("NVH_OLLAMA_BIN")
    if explicit and os.access(explicit, os.X_OK):
        return explicit
    # Defensive: check the rootless install locations directly so we
    # don't rely on PATH being inherited correctly into every subprocess.
    candidates: list[str] = []
    nvh_bin = os.environ.get("NVH_BIN")
    if nvh_bin:
        candidates.append(os.path.join(nvh_bin, "ollama"))
    nvh_home = os.environ.get("NVH_HOME")
    if nvh_home:
        candidates.append(os.path.join(nvh_home, "bin", "ollama"))
    home = os.path.expanduser("~")
    candidates.append(os.path.join(home, "nvhive", "bin", "ollama"))
    candidates.append(os.path.join(home, ".nvh", "bin", "ollama"))
    for candidate in candidates:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return shutil.which("ollama")


def _nvh_binary() -> list[str]:
    """Return the argv prefix that invokes the current nvh install."""
    nvh_exe = shutil.which("nvh") or sys.executable
    # Basename check (2026-06-10 audit): the previous endswith("python")
    # suffix test missed "python3" / "python3.12" — the names
    # sys.executable usually carries — so start_api spawned
    # `python3 serve --port N`, which tries to execute a script file
    # named "serve" and dies instantly.
    if os.path.basename(nvh_exe).lower().startswith("python"):
        return [nvh_exe, "-m", "nvh.cli.main"]
    return [nvh_exe]


def start_ollama(log_dir: str | None = None) -> tuple[bool, str]:
    """Start the Ollama daemon and wait for it to bind :11434.

    Mirrors ``install.sh``'s ``start_ollama_with_health_wait``: a real
    health gate (poll ``/api/tags``), not a fixed sleep. Returns
    ``(True, reason)`` on success, ``(False, reason)`` on failure.

    Wedged-Ollama recovery (2026-05-22 audit): if the port IS listening
    but ``/api/tags`` doesn't return a healthy response (OOM, hung load,
    leftover daemon from a previous session), kill the stale process
    before spawning a new one. Mirrors the kill_stale_api branch in
    start_api below; without this, the second spawn fails to bind and
    the user sees an opaque "did not bind 11434 in 15s" error.
    """
    ok, reason = ollama_healthy(OLLAMA_PORT, timeout=1.0)
    if ok:
        # Warm-restart preload (2026-06-10 audit): previously only a
        # fresh spawn preloaded, so `nvh services start` on a rig where
        # install.sh had already booted Ollama still hit the slow cold
        # first turn the preload exists to remove. Fire-and-forget +
        # NVH_OLLAMA_PRELOAD=0 opt-out, same as the spawn path below.
        preload_note = _preload_default_model()
        return True, f"already running ({reason})" + (f"; {preload_note}" if preload_note else "")
    # Port is held but unhealthy → kill the stale process so the new
    # spawn can bind. Same pattern as start_api below.
    if port_listening(OLLAMA_PORT):
        kill_stale_port(OLLAMA_PORT)
        for _ in range(10):
            if not port_listening(OLLAMA_PORT):
                break
            time.sleep(0.3)

    ollama_bin = _ollama_binary()
    if not ollama_bin:
        # Better diagnostic 2026-05-22: previously this returned the
        # bare "run install.sh first" which was confusing on a rig
        # WHERE install.sh JUST ran — install.sh's
        # install_rootless_ollama_binary had failed silently. Point
        # the user at the install log so they can see the actual
        # download/extract error.
        #
        # 2026-06-10 audit: the hint used to default to ~/nvhive, but
        # install.sh's default NVH_HOME is ~/.nvh (~/nvhive only on
        # persistent-mount auto-detect installs) — name both so the
        # user isn't sent to a path that doesn't exist.
        nvh_home = os.environ.get("NVH_HOME")
        if nvh_home:
            log_hint = os.path.join(nvh_home, "logs", "ollama-install.log")
        else:
            log_hint = (
                os.path.expanduser("~/.nvh/logs/ollama-install.log")
                + " (or ~/nvhive/logs/ollama-install.log on persistent-mount installs)"
            )
        return False, (
            f"ollama binary not found at $NVH_HOME/bin/ollama "
            f"(also checked ~/nvhive/bin/ollama, ~/.nvh/bin/ollama, and PATH). "
            f"install.sh's Ollama download likely failed — see {log_hint} "
            f"for the underlying error, then re-run "
            f"`curl -fsSL https://raw.githubusercontent.com/thatcooperguy/nvHive/main/install.sh | bash`"
        )

    log_path = None
    log_handle = None
    if log_dir:
        try:
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, "ollama.log")
            log_handle = open(log_path, "a", buffering=1, encoding="utf-8")
            stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            log_handle.write(f"\n--- nvh services start_ollama at {stamp} ---\n")
        except OSError:
            log_handle = None

    # 2026-06-10 audit: install.sh's start_ollama_with_health_wait spawns
    # with OLLAMA_MODELS="$models_dir" ($NVH_MODELS/ollama), but this
    # mirror passed only os.environ. From a shell that never sourced
    # nvh-env.sh (e.g. install.sh's printed retry hint), the daemon then
    # defaulted to ~/.ollama/models and /api/tags showed 0 models even
    # though install.sh just pulled them. setdefault keeps any explicit
    # user override; the layout already honors a pre-set OLLAMA_MODELS.
    spawn_env = os.environ.copy()
    try:
        from nvh.integrations.workspace.storage import storage_layout
        spawn_env.setdefault(
            "OLLAMA_MODELS", str(storage_layout().ollama_models_dir)
        )
    except Exception:
        pass  # best-effort — fall back to the daemon's own default
    try:
        subprocess.Popen(
            [ollama_bin, "serve"],
            stdout=log_handle or subprocess.DEVNULL,
            stderr=subprocess.STDOUT if log_handle else subprocess.DEVNULL,
            env=spawn_env,
            start_new_session=True,
        )
    except OSError as exc:
        return False, f"failed to spawn ollama: {exc}"

    timeout = ollama_boot_timeout()
    ok, reason = _wait_for(lambda: ollama_healthy(OLLAMA_PORT), timeout)
    if ok:
        preload_note = _preload_default_model()
        return True, f"healthy after wait ({reason})" + (f"; {preload_note}" if preload_note else "")
    return False, f"did not bind 11434 in {timeout}s ({reason})"


def _preload_default_model() -> str | None:
    """Fire-and-forget Ollama keep-alive preload of the default model.

    Closes the gap from the 2026-05-22 audit (B2): `ollama_healthy`
    returns True the instant `/api/tags` responds — well before any
    model weights are mmap'd into RAM. Without preloading, the user's
    FIRST chat turn cold-loads the configured default model inline
    (30-60s on CPU), looking like a hang.

    Strategy: POST `/api/generate` with empty prompt + `keep_alive`,
    which is Ollama's documented warmup pattern. Returns immediately
    (fire-and-forget thread). The user can opt out with
    NVH_OLLAMA_PRELOAD=0 if they want the slow-first-turn behavior
    (e.g. unit tests, scripted use).
    """
    if os.environ.get("NVH_OLLAMA_PRELOAD", "1").lower() in {"0", "false", "no", "off"}:
        return None
    # This detached, synchronous convenience path cannot hold/cancel a native
    # lease. Resolve policy before a model override can bypass configuration.
    try:
        from nvh.config.settings import load_config

        if load_config().atohi.enabled:
            return "model preload not attempted: shared resource admission is enabled"
    except Exception:
        return "model preload not attempted: resource admission settings could not be read"
    model = os.environ.get("NVH_DEFAULT_OLLAMA_MODEL", "").strip()
    if not model:
        # Best-effort lookup of the configured default model. Skip if
        # we can't determine it — preload is a nice-to-have, not a
        # correctness guarantee.
        try:
            from nvh.integrations.workspace.storage import storage_layout
            # config_dir honors the HIVE_CONFIG_HOME override install.sh
            # exports (2026-06-10 audit — the old hardcoded home/"config"
            # path never found an overridden config).
            config_path = storage_layout().config_dir / "config.yaml"
            if config_path.exists():
                text = config_path.read_text(encoding="utf-8", errors="replace")
                # Cheap inline scan; we don't want to import pyyaml just
                # for this. Only an `ollama/...` default may be preloaded
                # (2026-06-10 audit): the config has one default_model
                # per advisor section, and the old first-match-wins scan
                # grabbed whichever came first — e.g. openai's gpt-4o —
                # then POSTed it to Ollama's /api/generate, where the 404
                # was silently swallowed and the preload never happened.
                for line in text.splitlines():
                    stripped = line.strip()
                    if not stripped.startswith("default_model:"):
                        continue
                    candidate = stripped.split(":", 1)[1].strip().strip("\"'")
                    if candidate.startswith("ollama/"):
                        model = candidate.split("/", 1)[1]
                        break
                    # Non-Ollama advisor default — keep scanning.
        except Exception:
            return None
    if not model:
        return None

    def _kick() -> None:
        # Empty prompt + keep_alive is Ollama's documented warmup pattern.
        url = f"http://127.0.0.1:{OLLAMA_PORT}/api/generate"
        payload = json.dumps({
            "model": model,
            "prompt": "",
            "keep_alive": "10m",
            "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"content-type": "application/json"},
            method="POST",
        )
        try:
            # 60s — large models can take ~30s to mmap on slow disks.
            urllib.request.urlopen(req, timeout=60).read()
        except Exception:
            # Preload is best-effort; the cold-first-turn fallback path
            # in the actual Wizard request still works without it.
            pass

    import threading
    threading.Thread(target=_kick, name="ollama-preload", daemon=True).start()
    return None


def start_api(
    port: int = API_PORT_DEFAULT, log_dir: str | None = None
) -> tuple[bool, str]:
    """Start the API server (``nvh serve``) and wait for healthy.

    If something stale is already on the port we kill it first (PR #65's
    behavior, just at module level now). Returns when ``/v1/health``
    reports ``engine_initialized: true``.
    """
    running = port_listening(port)
    if running:
        ok, reason = api_healthy(port, timeout=2.0)
        if ok:
            return True, f"already running ({reason})"
        # Stale broken instance — exactly the failure mode PR #65 fixed.
        kill_stale_api(port)
        for _ in range(10):
            if not port_listening(port):
                break
            time.sleep(0.3)

    log_path = None
    log_handle = None
    if log_dir:
        try:
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, "api-server.log")
            log_handle = open(log_path, "a", buffering=1, encoding="utf-8")
            stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            log_handle.write(
                f"\n--- nvh services start_api at {stamp} ---\n"
            )
        except OSError:
            log_handle = None

    cmd = [*_nvh_binary(), "serve", "--port", str(port)]
    try:
        subprocess.Popen(
            cmd,
            stdout=log_handle or subprocess.DEVNULL,
            stderr=subprocess.STDOUT if log_handle else subprocess.DEVNULL,
            env=os.environ.copy(),
            start_new_session=True,
        )
    except OSError as exc:
        return False, f"failed to spawn nvh serve: {exc}"

    timeout = api_boot_timeout()
    ok, reason = _wait_for(lambda: api_healthy(port), timeout)
    if ok:
        return True, f"healthy after wait ({reason})"
    return False, f"did not become healthy in {timeout}s ({reason})"


def _webui_first_run() -> bool:
    """Detect whether the spawned ``nvh webui`` faces a first-run build.

    Mirrors webui()'s web_dir candidate resolution in nvh/cli/main.py:
    the first candidate with a package.json is the one the child will
    use. If that candidate lacks node_modules or a completed Next.js
    build (.next/BUILD_ID) — or no candidate exists at all — the child
    runs npm install + ``next build`` (or a full download) before it
    can bind the port, which takes minutes (2026-06-10 audit).
    Best-effort: any error means "assume warm start" so we never
    inflate the boot timeout spuriously.
    """
    try:
        from nvh.integrations.workspace.storage import storage_layout
        layout = storage_layout()
        package_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        candidates = [
            os.path.join(package_root, "web"),
            str(layout.home / "repo" / "web"),
            str(layout.webui_dir),
            os.path.join(os.getcwd(), "web"),
        ]
        web_dir = None
        for candidate in candidates:
            if os.path.isdir(candidate) and os.path.isfile(
                os.path.join(candidate, "package.json")
            ):
                web_dir = candidate
                break
        if web_dir is None:
            return True  # web/ must be downloaded + installed + built
        return not (
            os.path.isdir(os.path.join(web_dir, "node_modules"))
            and os.path.isfile(os.path.join(web_dir, ".next", "BUILD_ID"))
        )
    except Exception:
        return False


def start_webui(
    port: int = WEBUI_PORT_DEFAULT, log_dir: str | None = None
) -> tuple[bool, str]:
    """Start the WebUI via ``nvh webui --no-api`` and wait for the port.

    ``nvh services start`` already started + health-gated the API in the
    previous step, so we pass ``--no-api`` to keep the WebUI command from
    re-doing that work (and from auto-killing the API we just brought up
    if its health probe races). Returns when the WebUI port is listening.
    The child reads ``NVH_WEBUI_HOST`` from the same environment, so it binds
    where the wait below probes. The guard looks wider: a WebUI that is
    already up on another interface must not get a second one beside it.
    """
    if webui_listening_host(port):
        return True, "already listening"

    log_path = None
    log_handle = None
    if log_dir:
        try:
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, "webui.log")
            log_handle = open(log_path, "a", buffering=1, encoding="utf-8")
            stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            log_handle.write(
                f"\n--- nvh services start_webui at {stamp} ---\n"
            )
        except OSError:
            log_handle = None

    cmd = [
        *_nvh_binary(),
        "webui",
        "--port",
        str(port),
        "--no-api",
        "--no-open",
    ]
    try:
        subprocess.Popen(
            cmd,
            stdout=log_handle or subprocess.DEVNULL,
            stderr=subprocess.STDOUT if log_handle else subprocess.DEVNULL,
            env=os.environ.copy(),
            start_new_session=True,
        )
    except OSError as exc:
        return False, f"failed to spawn nvh webui: {exc}"

    # Adaptive gate (2026-06-10 audit): a first-run WebUI (npm install
    # + next build) takes minutes; the flat 30s timeout deterministically
    # reported failure while the detached build kept going and bound the
    # port later, contradicting the error the user was just shown.
    first_run = _webui_first_run()
    timeout = webui_boot_timeout(first_run=first_run)
    ok, reason = _wait_for(
        lambda: webui_port_listening(port), timeout, poll_every=0.5
    )
    if ok:
        return True, f"listening after wait ({reason})"
    if first_run:
        return False, (
            f"did not bind {port} in {timeout}s — first-run WebUI build "
            f"(npm install + next build) is likely still in progress in "
            f"the background; retry `nvh services start` in a few minutes "
            f"({reason})"
        )
    return False, f"did not bind {port} in {timeout}s ({reason})"


def start_pipeline(
    api_port: int = API_PORT_DEFAULT,
    webui_port: int = WEBUI_PORT_DEFAULT,
    log_dir: str | None = None,
    open_browser: bool = True,
    on_step: Any = None,
    on_step_begin: Any = None,
) -> StartResult:
    """Boot the full pipeline in order, aborting on the first hard failure.

    Order (also documented in ``docs/MAINTAINERS.md``):

        1. Ollama → wait for ``/api/tags``     (NVH_OLLAMA_BOOT_TIMEOUT)
        2. API    → wait for ``/v1/health``    (NVH_API_BOOT_TIMEOUT)
        3. WebUI  → wait for TCP LISTEN        (NVH_WEBUI_BOOT_TIMEOUT)

    If any step fails the rest are skipped and the result names the
    step + reason so ``nvh services start`` can render a clear error.

    ``on_step_begin(label)`` fires when a step starts (so a Rich Live
    table can flip the row to "starting"); ``on_step(label, ok, reason)``
    fires when the step finishes. The two callbacks let a TTY caller
    show a fluid status table instead of bursts of completed lines.

    Owner contract (2026-05-22): the browser only opens when ALL THREE
    services reported healthy. The pre-2026-05-22 behavior was to open
    the browser as part of ``nvh webui`` regardless of API engine state,
    which led to red "API offline" banners on the first page load on
    cold cloud rigs. Now the browser launch is gated on the pipeline
    actually reaching the end with ``failed is None``.
    """
    result = StartResult()
    if on_step is None:
        def on_step(label: str, ok: bool, reason: str) -> None:
            return None
    if on_step_begin is None:
        def on_step_begin(label: str) -> None:
            return None

    # Map each pipeline step to the log file the step writes to. On
    # failure, the pipeline populates result.log_path + result.log_tail
    # so the CLI can show the user the actual error without making
    # them hunt for the path. Every previously-failed retest cycle was
    # a user squinting at "did not become healthy in 20s" with no
    # further context.
    log_files = {
        "Ollama": os.path.join(log_dir, "ollama.log") if log_dir else None,
        "API":    os.path.join(log_dir, "api-server.log") if log_dir else None,
        "WebUI":  os.path.join(log_dir, "webui.log") if log_dir else None,
    }

    # 1. Ollama
    on_step_begin("Ollama")
    ok, reason = start_ollama(log_dir=log_dir)
    on_step("Ollama", ok, reason)
    if not ok:
        result.failed = "Ollama"
        result.reason = reason
        result.skipped = ["API", "WebUI", "Smoke test"]
        result.log_path = log_files["Ollama"]
        result.log_tail = read_log_tail(result.log_path)
        return result
    result.started.append("Ollama")

    # 2. API
    on_step_begin("API")
    ok, reason = start_api(port=api_port, log_dir=log_dir)
    on_step("API", ok, reason)
    if not ok:
        result.failed = "API"
        result.reason = reason
        result.skipped = ["WebUI", "Smoke test"]
        result.log_path = log_files["API"]
        result.log_tail = read_log_tail(result.log_path)
        return result
    result.started.append("API")

    # 3. WebUI
    on_step_begin("WebUI")
    ok, reason = start_webui(port=webui_port, log_dir=log_dir)
    on_step("WebUI", ok, reason)
    if not ok:
        result.failed = "WebUI"
        result.reason = reason
        result.skipped = ["Smoke test"]
        result.log_path = log_files["WebUI"]
        result.log_tail = read_log_tail(result.log_path)
        return result
    result.started.append("WebUI")

    # 4. End-to-end Wizard smoke test — the load-bearing "everything
    # actually works" check. Three services listening on ports is not
    # the same as "the Wizard can answer the user." This step POSTs a
    # real chat request and verifies a non-empty answer comes back.
    # Permissive: a fallback-mode answer (no local LLM) still counts
    # as ok for the browser-open decision — the user has a working
    # Wizard, just not yet a local one. Only true endpoint failures or
    # timeouts gate the browser.
    on_step_begin("Smoke test")
    ok, reason = wizard_smoke_test(api_port=api_port)
    on_step("Smoke test", ok, reason)
    if not ok:
        result.failed = "Smoke test"
        result.reason = reason
        # The smoke test fails because the API is unhealthy or its
        # Wizard path errored — both surface in api-server.log.
        result.log_path = log_files["API"]
        result.log_tail = read_log_tail(result.log_path)
        return result
    result.started.append("Smoke test")

    # Only NOW open the browser. The "good and working state" contract:
    # the user sees the WebUI for the first time when every service is
    # already verified healthy AND the Wizard can actually answer.
    # The chat home, not /setup: it carries the guided first run and links
    # to Settings → Get started. Opened where the WebUI answers: one that
    # was already running may be bound to another interface.
    if open_browser:
        url = webui_url(webui_port, webui_listening_host(webui_port))
        try:
            webbrowser.open(url)
        except Exception:
            pass

    return result


def restart_pipeline(
    api_port: int = API_PORT_DEFAULT,
    webui_port: int = WEBUI_PORT_DEFAULT,
    log_dir: str | None = None,
    open_browser: bool = True,
    on_step: Any = None,
    on_step_begin: Any = None,
) -> StartResult:
    """Graceful kill of all three services, then a fresh ``start_pipeline``.

    Ollama is left alone unless explicitly listening on a stale port —
    we want to preserve the warmed-up model cache when possible.
    """
    # Kill in reverse dependency order so the API isn't briefly orphaned
    # serving requests for a WebUI we're about to take down anyway.
    if webui_listening_host(webui_port):
        kill_stale_port(webui_port)
    if port_listening(api_port):
        kill_stale_api(api_port)
    # 1s settle between kill and start (matches the prompt contract).
    time.sleep(1.0)
    return start_pipeline(
        api_port=api_port,
        webui_port=webui_port,
        log_dir=log_dir,
        open_browser=open_browser,
        on_step=on_step,
        on_step_begin=on_step_begin,
    )


# ---------------------------------------------------------------------------
# Rendering — pretty status output. Used by both ``nvh services`` (default
# subcommand) and as the final beat of ``start`` / ``restart``.
# ---------------------------------------------------------------------------


def render_status_table(snap: ServicesSnapshot) -> str:
    """Return the markdown-style status table the prompt specifies."""
    rows = [
        ("Service", "Port", "Status", "Health", "Action"),
        ("------", "----", "------", "------", "------"),
    ]
    for s in snap.as_list():
        rows.append(
            (
                s.name,
                str(s.port),
                s.status_label,
                s.detail if s.detail else "-",
                s.suggested_action,
            )
        )
    widths = [
        max(len(row[i]) for row in rows) for i in range(len(rows[0]))
    ]
    lines = []
    for row in rows:
        line = "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))
        lines.append(line.rstrip())
    return "\n".join(lines)
