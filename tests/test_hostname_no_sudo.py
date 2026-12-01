"""``nvh/integrations/workspace/hostname.py`` never runs sudo.

``nvh webui`` calls ``add_hostname()`` on every start while the ``nvhive``
alias is missing. It used to append the alias to ``/etc/hosts`` through
``sudo -n`` whenever passwordless sudo existed: a root write with no approval
card and no audit note, on a product whose rule is that privileged actions
happen only behind an explicit approval. The module now starts no process at
all. When the alias is missing it hands back the one command the user can run
themselves, and ``localhost`` keeps working without it.

Hermetic: every way of starting a process is replaced by a recorder in which
``sudo -n true`` would succeed (the cloud GPU desktop case), the platform is
pinned, and the alias lookup and the ``/.dockerenv`` marker are faked, so the
tests read no real ``/etc/hosts`` and behave the same on Linux, macOS and
Windows.
"""

from __future__ import annotations

import ast
import os
import socket
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from nvh.integrations.workspace import hostname

SOURCE = Path(hostname.__file__).read_text(encoding="utf-8")
MANUAL_COMMAND = "sudo sh -c 'echo \"127.0.0.1  nvhive\" >> /etc/hosts'"
SANDBOX_ENV = ("SANDBOX", "FLATPAK_ID", "SNAP", "container")


def _path_without_dockerenv(*parts):
    """The real ``Path``, except that ``/.dockerenv`` never exists (CI may run in a container)."""
    real = Path(*parts)
    if real.as_posix() == "/.dockerenv":
        return SimpleNamespace(exists=lambda: False)
    return real


@pytest.fixture()
def spawned(monkeypatch) -> list[list[str]]:
    """Every process the module tries to start. Passwordless sudo "works" here."""
    calls: list[list[str]] = []

    def record(cmd) -> None:
        calls.append([cmd] if isinstance(cmd, str) else [str(part) for part in cmd])

    def fake_run(cmd, *args, **kwargs):
        record(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def fake_popen(cmd, *args, **kwargs):
        record(cmd)
        raise OSError("hostname.py must not start a process")

    def fake_system(cmd):
        record(cmd)
        return 0

    for name in ("run", "call", "check_call", "check_output"):
        monkeypatch.setattr(subprocess, name, fake_run)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(os, "system", fake_system)
    return calls


@pytest.fixture()
def plain_linux(monkeypatch) -> None:
    """A Linux box that is not a sandbox and has no ``nvhive`` alias yet."""
    for name in SANDBOX_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(hostname, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(hostname, "is_hostname_configured", lambda: False)
    monkeypatch.setattr(hostname, "Path", _path_without_dockerenv)


def test_missing_alias_hands_back_the_command_and_runs_nothing(spawned, plain_linux) -> None:
    ok, message = hostname.add_hostname()

    # Not added: the caller in `nvh webui` only announces the alias on True.
    assert ok is False
    assert MANUAL_COMMAND in message
    assert message.count("sudo sh -c") == 1  # one command, not a menu
    assert f"http://localhost:{hostname.WEBUI_PORT}" in message
    assert f"http://localhost:{hostname.API_PORT}" in message
    assert "Added" not in message
    assert spawned == []


def test_sandbox_detection_does_not_probe_sudo(spawned, plain_linux, monkeypatch) -> None:
    # An ordinary account that cannot write /etc/hosts is not a sandbox, and
    # finding that out must not cost a `sudo -n true` in the auth log.
    assert hostname.is_sandbox() is False
    assert spawned == []
    for name in SANDBOX_ENV:
        monkeypatch.setenv(name, "1")
        assert hostname.is_sandbox() is True
        monkeypatch.delenv(name)
    assert spawned == []


def test_sandbox_keeps_its_localhost_fallback(spawned, plain_linux, monkeypatch) -> None:
    monkeypatch.setenv("container", "podman")
    ok, message = hostname.add_hostname()

    assert ok is True
    assert message == (
        "Sandbox environment detected — using localhost\n"
        "  WebUI: http://localhost:3000\n"
        "  API:   http://localhost:8000\n"
        "  Hostname setup skipped (no root access needed)"
    )
    assert spawned == []


def test_alias_already_present_is_unchanged(spawned, plain_linux, monkeypatch) -> None:
    monkeypatch.setattr(hostname, "is_hostname_configured", lambda: True)

    assert hostname.add_hostname() == (
        True,
        "'nvhive' is already configured\n"
        "  WebUI: http://nvhive:3000\n"
        "  API:   http://nvhive:8000",
    )
    assert hostname.get_access_urls()["webui"] == "http://nvhive:3000"
    assert spawned == []


def test_windows_keeps_its_hosts_file_guidance(spawned, plain_linux, monkeypatch) -> None:
    monkeypatch.setattr(hostname, "sys", SimpleNamespace(platform="win32"))
    ok, message = hostname.add_hostname()

    assert ok is False
    assert hostname.HOSTS_ENTRY in message
    assert "Run as Administrator to edit." in message
    assert f"http://localhost:{hostname.WEBUI_PORT}" in message
    assert "sudo" not in message
    assert spawned == []


def test_removing_the_alias_is_still_a_command_for_the_user(spawned, plain_linux, monkeypatch) -> None:
    monkeypatch.setattr(hostname, "is_hostname_configured", lambda: True)
    ok, message = hostname.remove_hostname()

    assert ok is False
    assert "sudo sed -i" in message and "/etc/hosts" in message
    assert spawned == []


def test_the_module_cannot_start_a_process() -> None:
    """Source pin: no process-spawning import or call can come back unnoticed."""
    tree = ast.parse(SOURCE)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "subprocess" not in imported
    assert "pty" not in imported and "shlex" not in imported

    called = {
        f"{node.func.value.id}.{node.func.attr}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
    }
    assert not called & {
        "os.system", "os.popen", "os.execv", "os.execvp", "os.spawnv", "os.spawnvp", "os.posix_spawn",
    }
    assert not hasattr(hostname, "_has_sudo")


# ---------------------------------------------------------------------------
# The alias is used only when the hosts file maps it to 127.0.0.1, the address
# the WebUI binds. `nvh webui` prints and opens http://nvhive:<port> on the
# strength of this check, and the server no longer answers on any other
# address: a machine that is itself called nvhive (`127.0.1.1 nvhive` on
# Debian and Ubuntu) or a container started with --hostname nvhive got a URL
# that was refused.
# ---------------------------------------------------------------------------


@pytest.fixture()
def hosts(tmp_path, monkeypatch) -> SimpleNamespace:
    """A hosts file the test writes, and every name lookup the module makes (there must be none)."""
    state = SimpleNamespace(path=tmp_path / "hosts", lookups=[])
    monkeypatch.setattr(hostname, "_hosts_file", lambda: state.path)

    def record(name, *_args, **_kwargs):
        # A resolver that vouches for the alias: reading it would turn a
        # hosts file with no usable entry into "configured".
        state.lookups.append(name)
        return "127.0.0.1"

    monkeypatch.setattr(socket, "gethostbyname", record)
    monkeypatch.setattr(socket, "getaddrinfo", record)
    return state


@pytest.mark.parametrize(
    ("content", "configured"),
    [
        ("127.0.0.1  nvhive\n", True),  # the line add_hostname() hands the user
        ("127.0.0.1\tlocalhost nvhive  # added for nvHive\n", True),
        ("127.0.0.1 NVHive\n", True),  # host names are case-insensitive
        ("\ufeff127.0.0.1 nvhive\r\n", True),  # saved from Notepad: BOM and CRLF
        ("127.0.1.1 nvhive\n", False),  # Debian/Ubuntu: the machine's own name
        ("172.17.0.2 nvhive\n", False),  # a container started with --hostname nvhive
        ("::1 nvhive\n", False),  # the WebUI binds IPv4 loopback
        ("# 127.0.0.1  nvhive\n", False),  # commented out
        ("127.0.0.1 localhost  # nvhive\n", False),  # only in a trailing comment
        ("127.0.0.1 nvhive-gpu01 nvhive.lan\n", False),  # other names that contain it
        ("127.0.1.1 nvhive\n127.0.0.1  nvhive\n", False),  # a resolver may take the first line
        ("127.0.0.1 localhost\n", False),
        ("", False),
    ],
)
def test_alias_counts_only_when_the_hosts_file_maps_it_to_the_webui_address(hosts, content, configured) -> None:
    hosts.path.write_bytes(content.encode("utf-8"))

    assert hostname.is_hostname_configured() is configured
    assert hosts.lookups == []


def test_no_hosts_file_means_no_alias_and_no_name_lookup(hosts) -> None:
    # The old fallback asked the resolver for a bare `nvhive` on every start
    # without the alias: a network lookup that can stall, and whose answer
    # says nothing about the hosts file the user was asked to edit.
    assert not hosts.path.exists()

    assert hostname.is_hostname_configured() is False
    assert hosts.lookups == []


def test_an_unreadable_hosts_file_means_no_alias(hosts) -> None:
    hosts.path.mkdir()  # reading a directory raises OSError on every platform

    assert hostname.is_hostname_configured() is False


def test_the_hosts_file_is_found_on_each_platform(monkeypatch) -> None:
    for platform in ("linux", "darwin"):
        monkeypatch.setattr(hostname, "sys", SimpleNamespace(platform=platform))
        assert hostname._hosts_file() == Path("/etc/hosts")

    # Windows keeps it under the system root, which is not always C:\Windows.
    monkeypatch.setattr(hostname, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setenv("SystemRoot", "D:\\WinNT")
    assert hostname._hosts_file() == Path("D:\\WinNT") / "System32" / "drivers" / "etc" / "hosts"
    monkeypatch.delenv("SystemRoot")
    assert hostname._hosts_file() == Path("C:\\Windows") / "System32" / "drivers" / "etc" / "hosts"
