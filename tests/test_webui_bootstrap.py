from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import nvh.cli.main as cli_main
import nvh.cli.services as services

# Bound at import: the launch fixtures below replace the module attribute.
from nvh.integrations.workspace.hostname import (
    is_hostname_configured as _real_is_hostname_configured,
)


class _ConsoleSpy:
    def __init__(self) -> None:
        self.input_called = False
        self.messages: list[str] = []

    def input(self, _prompt: str) -> str:
        self.input_called = True
        return "n"

    def print(self, *args: object, **_kwargs: object) -> None:
        self.messages.append(" ".join(str(arg) for arg in args))


def test_rootless_node_install_assume_yes_skips_prompt(monkeypatch, tmp_path):
    import shutil
    import subprocess

    import nvh.integrations.workspace.storage as storage_mod
    from nvh.integrations import node_runtime

    layout = SimpleNamespace(
        runtime_dir=tmp_path / "runtimes",
        env=lambda: {},
    )
    console = _ConsoleSpy()

    monkeypatch.setattr(cli_main.sys, "platform", "linux")
    monkeypatch.setattr(storage_mod, "storage_layout", lambda: layout)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=1, stderr="offline"),
    )
    monkeypatch.setattr(
        node_runtime,
        "install_node_tarball",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )

    node, npm = cli_main._try_install_node_no_root(console, assume_yes=True)

    assert (node, npm) == (None, None)
    assert console.input_called is False


def test_rootless_node_discovery_supports_fnm_and_direct_layouts(tmp_path, monkeypatch):
    from nvh.integrations import node_runtime

    monkeypatch.setenv("FNM_DIR", str(tmp_path / "fnm"))
    fnm = tmp_path / "fnm" / "bin" / "fnm"
    fnm.parent.mkdir(parents=True)
    fnm.write_text("#!/usr/bin/env bash\n", encoding="utf-8")

    assert node_runtime.find_fnm_binary(tmp_path / "missing") == str(fnm)

    direct_bin = tmp_path / "runtimes" / "node" / "node-v22.99.0-linux-x64" / "bin"
    direct_bin.mkdir(parents=True)
    (direct_bin / "node").write_text("", encoding="utf-8")
    npm_name = "npm.cmd" if node_runtime.os.name == "nt" else "npm"
    (direct_bin / npm_name).write_text("", encoding="utf-8")

    assert node_runtime.find_rootless_node_bin(tmp_path / "runtimes") == direct_bin


def test_webui_npm_env_includes_bootstrapped_node_path(tmp_path, monkeypatch):
    import shutil

    import nvh.integrations.workspace.storage as storage_mod

    home = tmp_path / "nvhive"
    node_bin = home / "runtimes" / "node" / "current" / "bin"
    node_bin.mkdir(parents=True)
    (node_bin / "node").write_text("", encoding="utf-8")
    npm_name = "npm.cmd" if os.name == "nt" else "npm"
    (node_bin / npm_name).write_text("", encoding="utf-8")
    web_dir = tmp_path / "pkg" / "web"
    web_dir.mkdir(parents=True)
    (web_dir / "package.json").write_text('{"scripts":{"start":"next start"}}', encoding="utf-8")
    (web_dir / "package-lock.json").write_text("{}", encoding="utf-8")
    (web_dir / ".next").mkdir()
    (web_dir / ".next" / "BUILD_ID").write_text("test", encoding="utf-8")

    layout = SimpleNamespace(
        home=home,
        webui_dir=home / "webui",
        cache_dir=home / "cache",
        logs_dir=home / "logs",
        runtime_dir=home / "runtimes",
        env=lambda: {"NVH_HOME": str(home)},
    )
    captured_envs: list[dict[str, str]] = []

    def fake_which(name: str, path: str | None = None) -> str | None:
        if path and str(node_bin) in path.split(os.pathsep) and name in {"node", "npm", "npm.cmd"}:
            return str(node_bin / name)
        return None

    def fake_run(*_args, **kwargs):
        captured_envs.append(kwargs["env"])
        return subprocess.CompletedProcess(_args[0], 0, "", "")

    monkeypatch.setattr(storage_mod, "storage_layout", lambda: layout)
    monkeypatch.setattr(cli_main, "__file__", str(tmp_path / "pkg" / "nvh" / "cli" / "main.py"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(shutil, "which", fake_which)
    monkeypatch.setattr(
        cli_main,
        "_try_install_node_no_root",
        lambda *_args, **_kwargs: (str(node_bin / "node"), str(node_bin / "npm")),
    )
    monkeypatch.setattr(subprocess, "run", fake_run)

    cli_main.webui(
        install_only=True,
        port=3000,
        host=None,
        uninstall=False,
        clean=False,
        yes=True,
        no_api=True,
        api_port=8000,
        dev=False,
        open_browser=False,
        verbose=False,
    )

    assert captured_envs
    assert str(node_bin) in captured_envs[0]["PATH"].split(os.pathsep)


def test_webui_launch_opens_chat_home_in_browser(tmp_path, monkeypatch):
    """The browser lands on the chat home (the guided first run lives there), not on /setup."""
    import shutil
    import socket

    import nvh.integrations.workspace.hostname as hostname_mod
    import nvh.integrations.workspace.storage as storage_mod

    home = tmp_path / "nvhive"
    node_bin = home / "runtimes" / "node" / "current" / "bin"
    node_bin.mkdir(parents=True)
    (node_bin / "node").write_text("", encoding="utf-8")
    npm_name = "npm.cmd" if os.name == "nt" else "npm"
    (node_bin / npm_name).write_text("", encoding="utf-8")
    web_dir = tmp_path / "pkg" / "web"
    web_dir.mkdir(parents=True)
    (web_dir / "package.json").write_text('{"scripts":{"start":"next start"}}', encoding="utf-8")
    (web_dir / "node_modules").mkdir()
    (web_dir / ".next").mkdir()
    (web_dir / ".next" / "BUILD_ID").write_text("test", encoding="utf-8")

    layout = SimpleNamespace(
        home=home,
        webui_dir=home / "webui",
        cache_dir=home / "cache",
        logs_dir=home / "logs",
        runtime_dir=home / "runtimes",
        env=lambda: {"NVH_HOME": str(home)},
    )
    popen_calls: list[list[str]] = []

    def fake_which(name: str, path: str | None = None) -> str | None:
        if path and str(node_bin) in path.split(os.pathsep) and name in {"node", "npm", "npm.cmd"}:
            return str(node_bin / name)
        if name == "xdg-open":
            return "/usr/bin/xdg-open"
        return None

    class _FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def close(self):
            return None

        def __getattr__(self, name):
            # _api_reachable only used the connection as a context
            # manager, but post-#65 the same monkeypatched
            # `socket.create_connection` is reached by `_api_healthy`'s
            # urlopen → http.client, which calls setsockopt/settimeout/
            # sendall/recv. Make any unknown socket method raise OSError
            # so urlopen aborts cleanly and `_api_healthy` catches it as
            # `unreachable` — the kill+restart path that follows is
            # mocked downstream (subprocess.run is no-op).
            def _raise(*_a, **_kw):
                raise OSError("test fixture _FakeConnection has no real socket")
            return _raise

    def fake_create_connection(*_args, **_kwargs):
        return _FakeConnection()

    # 2026-06-10: webui() now port-availability-checks an EXPLICIT --port
    # via socket.socket().bind() (the cascade only triggers on the 0
    # sentinel). Make that bind a deterministic no-op so the launch-path
    # assertions below don't depend on whether :3000 happens to be free
    # on the machine running the suite (a leftover dev server would
    # otherwise make webui() raise typer.Exit(1) before opening the
    # browser). socket.socket is used nowhere else in this code path.
    class _FreePortSocket:
        def __init__(self, *_a, **_k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def bind(self, *_a, **_k):
            return None

        def setsockopt(self, *_a, **_k):
            return None

    class _FakePopen:
        def __init__(self, cmd, **_kwargs):
            popen_calls.append(list(cmd))

        def poll(self):
            return None

    monkeypatch.setattr(storage_mod, "storage_layout", lambda: layout)
    monkeypatch.setattr(hostname_mod, "is_hostname_configured", lambda: False)
    monkeypatch.delenv("NVH_WEBUI_HOST", raising=False)
    monkeypatch.setattr(cli_main, "__file__", str(tmp_path / "pkg" / "nvh" / "cli" / "main.py"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("NVH_FIREFOX_AUTO_INSTALL", "0")
    monkeypatch.setattr(shutil, "which", fake_which)
    monkeypatch.setattr(socket, "create_connection", fake_create_connection)
    monkeypatch.setattr(socket, "socket", lambda *_a, **_k: _FreePortSocket())
    monkeypatch.setattr(subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(_args[0], 0, "", ""),
    )

    cli_main.webui(
        install_only=False,
        port=3000,
        host=None,
        uninstall=False,
        clean=False,
        yes=True,
        no_api=True,
        api_port=8000,
        dev=False,
        open_browser=True,
        verbose=False,
    )

    for _ in range(20):
        if popen_calls:
            break
        time.sleep(0.05)

    assert ["/usr/bin/xdg-open", "http://127.0.0.1:3000"] in popen_calls
    assert not any("/setup" in arg for call in popen_calls for arg in call)


def test_webui_launch_prefers_rootless_firefox(tmp_path, monkeypatch):
    import shutil
    import socket

    import nvh.integrations.workspace.hostname as hostname_mod
    import nvh.integrations.workspace.storage as storage_mod

    home = tmp_path / "nvhive"
    node_bin = home / "runtimes" / "node" / "current" / "bin"
    node_bin.mkdir(parents=True)
    (node_bin / "node").write_text("", encoding="utf-8")
    npm_name = "npm.cmd" if os.name == "nt" else "npm"
    (node_bin / npm_name).write_text("", encoding="utf-8")
    firefox_bin = home / "apps" / "firefox" / "firefox"
    firefox_bin.parent.mkdir(parents=True)
    firefox_bin.write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    firefox_bin.chmod(0o755)
    web_dir = tmp_path / "pkg" / "web"
    web_dir.mkdir(parents=True)
    (web_dir / "package.json").write_text('{"scripts":{"start":"next start"}}', encoding="utf-8")
    (web_dir / "node_modules").mkdir()
    (web_dir / ".next").mkdir()
    (web_dir / ".next" / "BUILD_ID").write_text("test", encoding="utf-8")

    layout = SimpleNamespace(
        home=home,
        webui_dir=home / "webui",
        cache_dir=home / "cache",
        logs_dir=home / "logs",
        runtime_dir=home / "runtimes",
        apps_dir=home / "apps",
        tmp_dir=home / "cache" / "tmp",
        env=lambda: {"NVH_HOME": str(home)},
    )
    popen_calls: list[list[str]] = []

    def fake_which(name: str, path: str | None = None) -> str | None:
        if path and str(node_bin) in path.split(os.pathsep) and name in {"node", "npm", "npm.cmd"}:
            return str(node_bin / name)
        if name == "xdg-open":
            return "/usr/bin/xdg-open"
        return None

    class _FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def close(self):
            return None

        def __getattr__(self, name):
            # _api_reachable only used the connection as a context
            # manager, but post-#65 the same monkeypatched
            # `socket.create_connection` is reached by `_api_healthy`'s
            # urlopen → http.client, which calls setsockopt/settimeout/
            # sendall/recv. Make any unknown socket method raise OSError
            # so urlopen aborts cleanly and `_api_healthy` catches it as
            # `unreachable` — the kill+restart path that follows is
            # mocked downstream (subprocess.run is no-op).
            def _raise(*_a, **_kw):
                raise OSError("test fixture _FakeConnection has no real socket")
            return _raise

    def fake_create_connection(*_args, **_kwargs):
        return _FakeConnection()

    # See the matching note in test_webui_launch_opens_chat_home_in_browser:
    # make the explicit-port bind check a deterministic no-op so this
    # launch-path test doesn't depend on :3000 being free on the host.
    class _FreePortSocket:
        def __init__(self, *_a, **_k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def bind(self, *_a, **_k):
            return None

        def setsockopt(self, *_a, **_k):
            return None

    class _FakePopen:
        def __init__(self, cmd, **_kwargs):
            popen_calls.append(list(cmd))

        def poll(self):
            return None

    monkeypatch.setattr(storage_mod, "storage_layout", lambda: layout)
    monkeypatch.setattr(hostname_mod, "is_hostname_configured", lambda: False)
    monkeypatch.delenv("NVH_WEBUI_HOST", raising=False)
    monkeypatch.setattr(cli_main, "__file__", str(tmp_path / "pkg" / "nvh" / "cli" / "main.py"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(shutil, "which", fake_which)
    monkeypatch.setattr(socket, "create_connection", fake_create_connection)
    monkeypatch.setattr(socket, "socket", lambda *_a, **_k: _FreePortSocket())
    monkeypatch.setattr(subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(_args[0], 0, "", ""),
    )

    cli_main.webui(
        install_only=False,
        port=3000,
        host=None,
        uninstall=False,
        clean=False,
        yes=True,
        no_api=True,
        api_port=8000,
        dev=False,
        open_browser=True,
        verbose=False,
    )

    for _ in range(20):
        if popen_calls:
            break
        time.sleep(0.05)

    firefox_calls = [call for call in popen_calls if call[0] == str(firefox_bin)]
    assert firefox_calls
    assert firefox_calls[0][1:4] == ["--new-instance", "--no-remote", "--profile"]
    assert firefox_calls[0][4] == str(home / "state" / "browser-profiles" / "rootless-firefox")
    assert firefox_calls[0][-2] == "--new-window"
    assert firefox_calls[0][-1] == "http://127.0.0.1:3000"
    assert not any(call[0] == "/usr/bin/xdg-open" for call in popen_calls)


# ---------------------------------------------------------------------------
# `nvh webui` binds loopback unless told otherwise (--host / NVH_WEBUI_HOST),
# and the first-run flow lands on the chat home, not /setup.
# ---------------------------------------------------------------------------


@pytest.fixture()
def _no_webui_host_env(monkeypatch):
    """The developer's own NVH_WEBUI_HOST must not decide what these tests see."""
    monkeypatch.delenv("NVH_WEBUI_HOST", raising=False)


class TestWebuiBindHost:
    def test_defaults_to_loopback(self, _no_webui_host_env):
        assert services.WEBUI_HOST_DEFAULT == "127.0.0.1"
        assert services.webui_bind_host() == "127.0.0.1"
        assert services.webui_bind_host(None) == "127.0.0.1"

    def test_env_overrides_the_default(self, monkeypatch):
        monkeypatch.setenv("NVH_WEBUI_HOST", "0.0.0.0")
        assert services.webui_bind_host() == "0.0.0.0"

    def test_explicit_flag_beats_the_env(self, monkeypatch):
        monkeypatch.setenv("NVH_WEBUI_HOST", "0.0.0.0")
        assert services.webui_bind_host("192.168.1.20") == "192.168.1.20"
        assert services.webui_bind_host("127.0.0.1") == "127.0.0.1"

    def test_blank_values_fall_through(self, monkeypatch):
        monkeypatch.setenv("NVH_WEBUI_HOST", "  ")
        assert services.webui_bind_host("") == "127.0.0.1"

    def test_localhost_is_bound_as_ipv4_loopback(self, monkeypatch):
        """Node resolves `localhost` to ::1 first on Windows 11; the probes are on 127.0.0.1."""
        assert services.webui_bind_host("localhost") == "127.0.0.1"
        monkeypatch.setenv("NVH_WEBUI_HOST", "LOCALHOST")
        assert services.webui_bind_host() == "127.0.0.1"


class TestWebuiLocalHostAndUrl:
    def test_loopback_and_wildcards_are_reached_on_loopback(self, _no_webui_host_env):
        assert services.webui_local_host() == "127.0.0.1"
        assert services.webui_local_host("0.0.0.0") == "127.0.0.1"
        assert services.webui_local_host("::") == "::1"
        assert services.webui_local_host("::1") == "::1"

    def test_a_specific_interface_is_reached_only_on_itself(self):
        assert services.webui_local_host("192.168.1.20") == "192.168.1.20"

    def test_url_is_the_chat_home_on_ipv4_loopback(self, _no_webui_host_env):
        assert services.webui_url(3000) == "http://127.0.0.1:3000"
        assert services.webui_url(3000, "0.0.0.0") == "http://127.0.0.1:3000"
        assert services.webui_url(80) == "http://127.0.0.1"
        assert "/setup" not in services.webui_url(3000)
        assert "localhost" not in services.webui_url(3000)

    def test_url_follows_the_env(self, monkeypatch):
        monkeypatch.setenv("NVH_WEBUI_HOST", "192.168.1.20")
        assert services.webui_url(3000) == "http://192.168.1.20:3000"

    def test_ipv6_hosts_are_bracketed(self):
        assert services.webui_url(3000, "::1") == "http://[::1]:3000"
        assert services.webui_url(3000, "::") == "http://[::1]:3000"

    def test_alias_names_only_a_server_that_answers_on_loopback(self):
        """`nvhive` is a hosts entry for 127.0.0.1."""
        assert services.webui_url(3000, "127.0.0.1", alias="nvhive") == "http://nvhive:3000"
        assert services.webui_url(80, "0.0.0.0", alias="nvhive") == "http://nvhive"
        assert services.webui_url(3000, "192.168.1.20", alias="nvhive") == "http://192.168.1.20:3000"


class TestWebuiServerCommand:
    def test_start_passes_host_and_port_to_next(self):
        assert services.webui_server_command("npm", dev=False, host="127.0.0.1", port=3000) == [
            "npm", "run", "start", "--", "-H", "127.0.0.1", "-p", "3000",
        ]

    def test_dev_passes_host_and_port_to_next(self):
        assert services.webui_server_command("/x/npm.cmd", dev=True, host="0.0.0.0", port=8080) == [
            "/x/npm.cmd", "run", "dev", "--", "-H", "0.0.0.0", "-p", "8080",
        ]


class TestWebuiExposureWarning:
    @pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.2", "::1"])
    def test_loopback_is_silent(self, host):
        assert services.webui_exposure_warning(host, 3000) is None

    @pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.20", "studio.lan"])
    def test_a_wider_bind_names_the_proxy_and_the_fix(self, host):
        warning = services.webui_exposure_warning(host, 3000)
        assert warning is not None and "\n" not in warning
        assert f"WebUI bound to {host}" in warning
        assert "proxies /api/*" in warning and "port 3000" in warning
        assert "Set HIVE_API_KEY first, or bind to 127.0.0.1." in warning


class _WebuiLaunch:
    """A fake checkout, Node and socket layer around ``cli_main.webui``; nothing real is spawned."""

    def __init__(self, tmp_path, monkeypatch) -> None:
        import shutil
        import socket

        import nvh.integrations.workspace.hostname as hostname_mod
        import nvh.integrations.workspace.storage as storage_mod

        home = tmp_path / "nvhive"
        node_bin = home / "runtimes" / "node" / "current" / "bin"
        node_bin.mkdir(parents=True)
        (node_bin / "node").write_text("", encoding="utf-8")
        (node_bin / ("npm.cmd" if os.name == "nt" else "npm")).write_text("", encoding="utf-8")
        web_dir = tmp_path / "pkg" / "web"
        web_dir.mkdir(parents=True)
        (web_dir / "package.json").write_text('{"scripts":{"start":"next start"}}', encoding="utf-8")
        (web_dir / "node_modules").mkdir()
        (web_dir / ".next").mkdir()
        (web_dir / ".next" / "BUILD_ID").write_text("test", encoding="utf-8")
        layout = SimpleNamespace(
            home=home,
            webui_dir=home / "webui",
            cache_dir=home / "cache",
            logs_dir=home / "logs",
            runtime_dir=home / "runtimes",
            env=lambda: {"NVH_HOME": str(home)},
        )

        self.npm = str(node_bin / "npm")
        self.run_calls: list[list[str]] = []
        self.binds: list[tuple] = []
        self.waited_on: list[tuple] = []
        self.opened: list[str] = []
        self.noted_while_running: list[str | None] = []
        self.console = _ConsoleSpy()
        launch = self

        def fake_which(name: str, path: str | None = None) -> str | None:
            if path and str(node_bin) in path.split(os.pathsep) and name in {"node", "npm", "npm.cmd"}:
                return str(node_bin / name)
            return None

        class _Socket:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def bind(self, address):
                launch.binds.append(address)

        class _Connection:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        def fake_create_connection(address, *_a, **_k):
            launch.waited_on.append(address)
            return _Connection()

        def fake_run(cmd, *_a, **_k):
            launch.run_calls.append(list(cmd))
            if list(cmd[:2]) == [launch.npm, "run"]:
                # What `nvh services` in another shell reads while the server is up.
                launch.noted_while_running.append(services.noted_webui_host(int(cmd[-1])))
            return subprocess.CompletedProcess(cmd, 0, "", "")

        monkeypatch.delenv("NVH_WEBUI_HOST", raising=False)
        # A GUI session with no browser binary on PATH: an auto-open falls
        # through to webbrowser.open, which records the URL.
        monkeypatch.setenv("DISPLAY", ":0")
        monkeypatch.delenv("NVH_BROWSER", raising=False)
        monkeypatch.setenv("NVH_FIREFOX_AUTO_INSTALL", "0")
        monkeypatch.setattr(storage_mod, "storage_layout", lambda: layout)
        monkeypatch.setattr(hostname_mod, "is_hostname_configured", lambda: False)
        monkeypatch.setattr(hostname_mod, "add_hostname", lambda: (True, "localhost"))
        monkeypatch.setattr(services, "port_listening", lambda *_a, **_k: False)
        monkeypatch.setattr(cli_main, "__file__", str(tmp_path / "pkg" / "nvh" / "cli" / "main.py"))
        monkeypatch.setattr(cli_main, "console", self.console)
        monkeypatch.setattr(cli_main.webbrowser, "open", lambda url: launch.opened.append(url) or True)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(shutil, "which", fake_which)
        monkeypatch.setattr(socket, "socket", lambda *_a, **_k: _Socket())
        monkeypatch.setattr(socket, "create_connection", fake_create_connection)
        monkeypatch.setattr(subprocess, "run", fake_run)

    def start(self, **overrides) -> None:
        params = dict(
            install_only=False, port=3000, host=None, uninstall=False, clean=False, yes=True,
            no_api=True, api_port=8000, dev=False, open_browser=False, verbose=False,
        )
        params.update(overrides)
        cli_main.webui(**params)

    @property
    def next_command(self) -> list[str]:
        commands = [cmd for cmd in self.run_calls if cmd[:2] == [self.npm, "run"]]
        assert len(commands) == 1, self.run_calls
        return commands[0]

    @property
    def output(self) -> str:
        return "\n".join(self.console.messages)

    def wait_for_browser(self) -> list[str]:
        """The URLs the background auto-open thread handed to the browser."""
        for _ in range(100):
            if self.opened:
                break
            time.sleep(0.05)
        return self.opened


@pytest.fixture()
def webui_launch(tmp_path, monkeypatch) -> _WebuiLaunch:
    return _WebuiLaunch(tmp_path, monkeypatch)


def test_webui_binds_loopback_by_default(webui_launch):
    """Next.js binds every interface when it is given only a port; `nvh webui` now names the host."""
    webui_launch.start()

    assert webui_launch.next_command == [webui_launch.npm, "run", "start", "--", "-H", "127.0.0.1", "-p", "3000"]
    assert webui_launch.binds == [("127.0.0.1", 3000)]  # the free-port check, on the same interface
    assert "WebUI bound to" not in webui_launch.output


def test_webui_dev_mode_binds_loopback_too(webui_launch):
    webui_launch.start(dev=True)

    assert webui_launch.next_command == [webui_launch.npm, "run", "dev", "--", "-H", "127.0.0.1", "-p", "3000"]


def test_webui_env_overrides_the_default_host_and_warns(webui_launch, monkeypatch):
    monkeypatch.setenv("NVH_WEBUI_HOST", "0.0.0.0")
    webui_launch.start()

    assert webui_launch.next_command[-4:] == ["-H", "0.0.0.0", "-p", "3000"]
    warnings = [line for line in webui_launch.console.messages if "WebUI bound to 0.0.0.0" in line]
    assert len(warnings) == 1
    assert "proxies /api/*" in warnings[0] and "Set HIVE_API_KEY first" in warnings[0]
    # A wildcard bind is still opened on this machine's loopback.
    assert "  WebUI: http://127.0.0.1:3000" in webui_launch.console.messages


def test_webui_explicit_host_beats_the_env(webui_launch, monkeypatch):
    monkeypatch.setenv("NVH_WEBUI_HOST", "0.0.0.0")
    webui_launch.start(host="127.0.0.1")

    assert webui_launch.next_command[-4:] == ["-H", "127.0.0.1", "-p", "3000"]
    assert "WebUI bound to" not in webui_launch.output


def test_webui_specific_interface_is_probed_and_opened_on_itself(webui_launch):
    webui_launch.start(host="192.168.1.20", open_browser=True)

    assert webui_launch.next_command[-4:] == ["-H", "192.168.1.20", "-p", "3000"]
    assert webui_launch.binds == [("192.168.1.20", 3000)]
    assert webui_launch.wait_for_browser() == ["http://192.168.1.20:3000"]
    # The auto-open waited for the port on the interface the server binds.
    assert [address for address in webui_launch.waited_on if address[1] == 3000] == [("192.168.1.20", 3000)]
    assert "  WebUI: http://192.168.1.20:3000" in webui_launch.console.messages


def test_webui_ipv6_host_is_printed_with_its_brackets_escaped(webui_launch):
    """Rich reads ``[fd00::5]`` as markup and printed ``http://:3000``. What is
    handed to the console has the bracket escaped; what is opened does not."""
    webui_launch.start(host="fd00::5", open_browser=True)

    assert webui_launch.next_command[-4:] == ["-H", "fd00::5", "-p", "3000"]
    assert webui_launch.wait_for_browser() == ["http://[fd00::5]:3000"]
    printed = [m for m in webui_launch.console.messages if m.startswith("  WebUI: ")]
    assert printed == ["  WebUI: http://" + chr(92) + "[fd00::5]:3000"]


def test_webui_auto_open_waits_on_ipv4_loopback_and_opens_the_chat_home(webui_launch):
    webui_launch.start(open_browser=True)

    assert webui_launch.wait_for_browser() == ["http://127.0.0.1:3000"]
    assert [address for address in webui_launch.waited_on if address[1] == 3000] == [("127.0.0.1", 3000)]


def test_webui_host_flag_reaches_the_command_through_typer(webui_launch):
    from typer.testing import CliRunner

    result = CliRunner().invoke(
        cli_main.app, ["webui", "--host", "0.0.0.0", "--port", "3000", "--no-api", "--no-open"],
    )

    assert result.exit_code == 0, result.output
    assert webui_launch.next_command[-4:] == ["-H", "0.0.0.0", "-p", "3000"]


def test_webui_help_lists_the_host_flag():
    import re

    from typer.testing import CliRunner

    result = CliRunner().invoke(cli_main.app, ["webui", "--help"], env={"COLUMNS": "200"})
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert result.exit_code == 0
    assert "--host" in plain and "NVH_WEBUI_HOST" in plain


def test_webui_prints_the_chat_home_and_points_at_setup(webui_launch):
    webui_launch.start()

    assert "  WebUI: http://127.0.0.1:3000" in webui_launch.console.messages
    pointer = [line for line in webui_launch.console.messages if "/setup" in line]
    assert len(pointer) == 1
    assert "Setup lives at http://127.0.0.1:3000/setup (Settings → Get started)" in pointer[0]
    assert not any(line.strip().startswith("Browser:") for line in webui_launch.console.messages)


def test_webui_keeps_the_nvhive_alias_on_a_loopback_bind(webui_launch, monkeypatch):
    import nvh.integrations.workspace.hostname as hostname_mod

    monkeypatch.setattr(hostname_mod, "is_hostname_configured", lambda: True)
    webui_launch.start()

    assert "  WebUI: http://nvhive:3000" in webui_launch.console.messages
    assert webui_launch.next_command[-4:] == ["-H", "127.0.0.1", "-p", "3000"]


@pytest.mark.parametrize(
    ("hosts_line", "url"),
    [
        ("127.0.0.1  nvhive", "http://nvhive:3000"),
        ("127.0.1.1 nvhive", "http://127.0.0.1:3000"),  # a Debian/Ubuntu machine that is itself called nvhive
        ("172.17.0.2 nvhive", "http://127.0.0.1:3000"),  # a container started with --hostname nvhive
        ("# 127.0.0.1  nvhive", "http://127.0.0.1:3000"),
    ],
)
def test_webui_uses_the_alias_only_when_hosts_maps_it_to_the_bound_address(
    webui_launch, monkeypatch, tmp_path, hosts_line, url,
):
    """The server answers on 127.0.0.1 only, so a name that points anywhere else is refused."""
    import nvh.integrations.workspace.hostname as hostname_mod

    hosts = tmp_path / "hosts"
    hosts.write_text(hosts_line + "\n", encoding="utf-8")
    monkeypatch.setattr(hostname_mod, "_hosts_file", lambda: hosts)
    monkeypatch.setattr(hostname_mod, "is_hostname_configured", _real_is_hostname_configured)
    webui_launch.start(open_browser=True)

    assert f"  WebUI: {url}" in webui_launch.console.messages
    assert webui_launch.wait_for_browser() == [url]


def test_webui_notes_a_bind_loopback_cannot_reach_while_it_runs(webui_launch):
    """`--host` lives only in this process: the note is how `nvh services` in another shell finds it."""
    webui_launch.start(host="192.168.1.20")

    assert webui_launch.noted_while_running == ["192.168.1.20"]
    # Gone once the server has exited, so a later status does not chase it.
    assert services.noted_webui_host(3000) is None


def test_webui_default_bind_leaves_no_note_and_clears_a_stale_one(webui_launch):
    services.note_webui_bind(3000, "192.168.1.20")  # left behind by a WebUI that was killed
    webui_launch.start()

    assert webui_launch.noted_while_running == [None]
    assert services.noted_webui_host(3000) is None


def test_next_dev_server_allows_every_origin_nvh_opens_on_this_machine(_no_webui_host_env):
    """`nvh webui --dev` opens 127.0.0.1 (or [::1], or the nvhive alias), never `localhost`.

    Next's dev server answers /_next requests that carry an Origin (the Fast
    Refresh websocket) only for `localhost`, the `-H` value and
    `allowedDevOrigins`. With `--host 0.0.0.0` the `-H` value is 0.0.0.0, so
    the page nvh opens was refused with a 403 and stopped refreshing.
    """
    import re

    config = (Path(__file__).resolve().parents[1] / "web" / "next.config.js").read_text(encoding="utf-8")
    lines = [line for line in config.splitlines() if line.strip().startswith("allowedDevOrigins:")]
    assert len(lines) == 1, "next.config.js must list allowedDevOrigins on one line"
    allowed = set(re.findall(r"'([^']+)'", lines[0])) | {"localhost"}

    opened = [services.webui_url(3000, bind) for bind in ("127.0.0.1", "0.0.0.0", "::", "::1")]
    opened.append(services.webui_url(3000, "0.0.0.0", alias="nvhive"))
    for url in opened:
        # The Origin's hostname as Next parses it: an IPv6 literal keeps its brackets.
        origin_host = url.removeprefix("http://").rsplit(":", 1)[0]
        assert origin_host in allowed, f"{url} is not an allowed dev origin"
    # Loopback names only: a LAN address here would let any page on that host reach the dev server.
    assert allowed == {"localhost", "127.0.0.1", "[::1]", "nvhive"}


def test_workstation_launch_leaves_the_host_to_the_default():
    """`nvh workstation --launch` calls webui() directly, so it must pass host (a bare call would
    hand the function Typer's OptionInfo default)."""
    import inspect

    assert "host" in inspect.signature(cli_main.webui).parameters
    body = inspect.getsource(cli_main.workstation)
    call = body.split("webui(", 1)[1].split(")", 1)[0]
    assert "host=None" in call


# -- nvh services: the pipeline opens the chat home and probes where the WebUI binds --


def _pipeline_all_green(monkeypatch) -> list[str]:
    opened: list[str] = []
    monkeypatch.setattr(services, "start_ollama", lambda log_dir=None: (True, "ok"))
    monkeypatch.setattr(services, "start_api", lambda port=8000, log_dir=None: (True, "ok"))
    monkeypatch.setattr(services, "start_webui", lambda port=3000, log_dir=None: (True, "ok"))
    monkeypatch.setattr(services, "wizard_smoke_test", lambda api_port=8000, timeout=90.0: (True, "ok: fake"))
    monkeypatch.setattr(services.webbrowser, "open", lambda url: opened.append(url) or True)
    # No real connect: nothing answers, so the URL is the one this shell's settings give.
    monkeypatch.setattr(services, "port_listening", lambda port, host="127.0.0.1", timeout=0.5: False)
    return opened


def test_start_pipeline_opens_the_chat_home_not_setup(monkeypatch, _no_webui_host_env):
    opened = _pipeline_all_green(monkeypatch)

    result = services.start_pipeline(webui_port=3000, open_browser=True)

    assert result.ok
    assert opened == ["http://127.0.0.1:3000"]


def test_start_pipeline_opens_where_the_webui_is_bound(monkeypatch):
    monkeypatch.setenv("NVH_WEBUI_HOST", "192.168.1.20")
    opened = _pipeline_all_green(monkeypatch)

    services.start_pipeline(webui_port=3001, open_browser=True)

    assert opened == ["http://192.168.1.20:3001"]


def test_start_pipeline_opens_a_webui_that_was_already_up_where_it_answers(monkeypatch, _no_webui_host_env):
    """Started in another shell with `--host 192.168.1.20`: the start guard leaves it in place,
    so the browser has to go there and not to this shell's 127.0.0.1."""
    opened = _pipeline_all_green(monkeypatch)
    services.note_webui_bind(3000, "192.168.1.20")
    monkeypatch.setattr(
        services, "port_listening", lambda port, host="127.0.0.1", timeout=0.5: host == "192.168.1.20",
    )

    services.start_pipeline(webui_port=3000, open_browser=True)

    assert opened == ["http://192.168.1.20:3000"]


def test_start_pipeline_does_not_open_a_browser_when_told_not_to(monkeypatch, _no_webui_host_env):
    opened = _pipeline_all_green(monkeypatch)

    services.start_pipeline(open_browser=False)

    assert opened == []


@pytest.mark.parametrize(
    ("env_host", "probed"),
    [(None, "127.0.0.1"), ("0.0.0.0", "127.0.0.1"), ("192.168.1.20", "192.168.1.20")],
)
def test_webui_probes_follow_the_bind_host(monkeypatch, env_host, probed):
    """A WebUI bound to 127.0.0.1 is probed on 127.0.0.1 (never localhost / ::1)."""
    if env_host is None:
        monkeypatch.delenv("NVH_WEBUI_HOST", raising=False)
    else:
        monkeypatch.setenv("NVH_WEBUI_HOST", env_host)
    seen: list[tuple[int, str]] = []

    def fake_port_listening(port: int, host: str = "127.0.0.1", timeout: float = 0.5) -> bool:
        seen.append((port, host))
        return port == 3000

    monkeypatch.setattr(services, "port_listening", fake_port_listening)
    monkeypatch.setattr(services, "ollama_healthy", lambda *a, **k: (False, "down"))
    monkeypatch.setattr(services, "api_healthy", lambda *a, **k: (False, "down"))

    assert services.webui_port_listening(3000) == (True, "listening")
    assert services.snapshot(api_port=8000, webui_port=3000).webui.running is True
    assert services.start_webui(port=3000) == (True, "already listening")
    assert [host for port, host in seen if port == 3000] == [probed, probed, probed]
    # Ollama and the API stay on IPv4 loopback whatever the WebUI does.
    assert {host for port, host in seen if port != 3000} == {"127.0.0.1"}


@pytest.mark.parametrize(("flag", "lead"), [("--no-open", "WebUI at"), ("--open", "Browser →")])
def test_services_start_prints_the_chat_home_and_points_at_setup(monkeypatch, _no_webui_host_env, flag, lead):
    from typer.testing import CliRunner

    seen: dict[str, object] = {}

    def fake_start_pipeline(**kwargs):
        seen.update(kwargs)
        result = services.StartResult()
        result.started = ["Ollama", "API", "WebUI", "Smoke test"]
        return result

    monkeypatch.setattr(services, "start_pipeline", fake_start_pipeline)
    monkeypatch.setattr(cli_main, "_services_render_console", lambda _snap: None)
    monkeypatch.setattr(services, "snapshot", lambda **_k: None)
    # No real connect: the URL falls back to where this shell would bind the WebUI.
    monkeypatch.setattr(services, "port_listening", lambda *_a, **_k: False)

    result = CliRunner().invoke(cli_main.services_app, ["start", flag], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    assert seen["open_browser"] is (flag == "--open")
    assert f"{lead} http://127.0.0.1:3000" in result.output
    assert "Setup lives at http://127.0.0.1:3000/setup (Settings → Get started)" in result.output
    # The destination is the chat home: /setup appears only in the pointer line.
    assert result.output.count("/setup") == 1


def test_services_start_names_a_webui_that_answers_on_another_interface(monkeypatch, _no_webui_host_env):
    """The receipt names the URL `start_pipeline` opened, which is where the WebUI answers."""
    from typer.testing import CliRunner

    def fake_start_pipeline(**_kwargs):
        result = services.StartResult()
        result.started = ["Ollama", "API", "WebUI", "Smoke test"]
        return result

    monkeypatch.setattr(services, "start_pipeline", fake_start_pipeline)
    monkeypatch.setattr(cli_main, "_services_render_console", lambda _snap: None)
    monkeypatch.setattr(services, "snapshot", lambda **_k: None)
    services.note_webui_bind(3000, "192.168.1.20")
    monkeypatch.setattr(
        services, "port_listening", lambda port, host="127.0.0.1", timeout=0.5: host == "192.168.1.20",
    )

    result = CliRunner().invoke(cli_main.services_app, ["start", "--no-open"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    assert "WebUI at http://192.168.1.20:3000" in result.output
    assert "Setup lives at http://192.168.1.20:3000/setup (Settings → Get started)" in result.output
    assert "127.0.0.1:3000" not in result.output


def test_services_start_help_no_longer_promises_setup():
    import re

    from typer.testing import CliRunner

    result = CliRunner().invoke(cli_main.services_app, ["start", "--help"], env={"COLUMNS": "200"})
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert result.exit_code == 0
    assert "/setup" not in plain
    assert "chat home" in plain
