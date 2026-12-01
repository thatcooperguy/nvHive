"""API auth hardening: registration, the routes that answered without the key,
the avatar route's home, ``/v1/smart`` and ``kill_process``'s argv.

Four holes a security read of 0.47.0 found, each pinned here:

- ``POST /v1/auth/register`` took anyone: the first caller became admin and the
  token that account logs in for is admitted before ``HIVE_API_KEY`` is looked
  at, so a keyed API was one registration away from open.
- ``/metrics``, ``/v1/metrics``, ``/v1/system/gpu``,
  ``/v1/system/recommendations``, ``/v1/quota`` and ``/v1/quota/{provider}``
  answered a keyed API without the key.
- ``GET /v1/wizard/profiles/{name}/avatar`` let the caller name the directory
  it reads (``home_dir``), with no credential.
- ``POST /v1/smart`` ran a detected ``delete`` / ``kill`` / ``install`` /
  ``move`` / ``download`` straight away, and ``kill_process`` built its
  command line through a shell.

The engine is a one-provider double and the app is driven without its
lifespan, as in tests/test_auth.py.
"""

from __future__ import annotations

import asyncio
import sys
import types
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import nvh.api.server as server_module
import nvh.auth.auth as auth_module
import nvh.core.system_tools as system_tools
from nvh.api.server import app
from nvh.config.settings import (
    BudgetConfig,
    CacheConfig,
    CouncilConfig,
    CouncilModeConfig,
    DefaultsConfig,
    ProviderConfig,
    RoutingConfig,
)
from nvh.core.action_detector import _ACTION_PATTERNS
from nvh.core.engine import Engine
from nvh.core.tools import ToolRegistry
from nvh.providers.base import CompletionResponse, HealthStatus, ModelInfo, Usage
from nvh.providers.registry import ProviderRegistry

KEY = "k-for-hardening"
BEARER = {"Authorization": f"Bearer {KEY}"}
# A TestClient is ("testclient", 50000) talking to http://testserver unless told
# otherwise; this is the owner's own browser on the machine nvHive runs on.
LOOPBACK = {"base_url": "http://127.0.0.1:8000", "client": ("127.0.0.1", 50000)}
# Someone else on the network who typed the same URL (TEST-NET-3, RFC 5737).
ELSEWHERE = {"base_url": "http://127.0.0.1:8000", "client": ("203.0.113.9", 50000)}
PASSWORD = "correct-horse-battery"
_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


class _Provider:
    name = "alpha"

    async def complete(self, messages, model=None, **kwargs):
        return CompletionResponse(
            content="ok", model=model or "m", provider="alpha",
            usage=Usage(input_tokens=1, output_tokens=1, total_tokens=2),
            cost_usd=Decimal("0"), latency_ms=1,
        )

    async def list_models(self):
        return [ModelInfo(model_id="m", provider="alpha")]

    async def health_check(self):
        return HealthStatus(provider="alpha", healthy=True, latency_ms=1)

    def estimate_tokens(self, text):
        return max(1, len(text) // 4)


def _engine() -> Engine:
    config = CouncilConfig(
        defaults=DefaultsConfig(provider="alpha", model="m"),
        providers={"alpha": ProviderConfig(enabled=True, default_model="m")},
        council=CouncilModeConfig(quorum=1, timeout=5, default_weights={"alpha": 1.0}, synthesis_provider="alpha"),
        routing=RoutingConfig(), budget=BudgetConfig(),
        cache=CacheConfig(enabled=False, ttl_seconds=1, max_size=1),
    )
    registry = ProviderRegistry()
    registry.register("alpha", _Provider())
    engine = Engine(config=config, registry=registry)
    engine._initialized = True
    engine._context_files = []
    return engine


class _PlainHasher:
    """Stands in for passlib's bcrypt context (``hash`` / ``verify``).

    These tests are about who may create an account, not about bcrypt, and
    passlib 1.7.4 cannot hash at all once bcrypt 5 is installed, so a real
    context would make them pass or fail with the resolver's pick.
    """

    def hash(self, password: str) -> str:
        return f"plain${password}"

    def verify(self, password: str, hashed: str) -> bool:
        return hashed == f"plain${password}"


@pytest.fixture()
def api(sync_db, monkeypatch):
    """``api(**TestClient kwargs)`` builds a client; open mode, bind host unknown."""
    monkeypatch.setattr(auth_module, "pwd_context", _PlainHasher())
    monkeypatch.delenv("HIVE_API_KEY", raising=False)
    monkeypatch.delenv("NVH_API_BIND_HOST", raising=False)
    # Through the State dict: pytest 9.2's setattr records a Starlette State
    # key as absent (see TestHealthFacts._bind_host in tests/test_api.py).
    monkeypatch.setitem(app.state._state, "bind_host", None)
    original = server_module._engine
    server_module._engine = _engine()
    server_module._auth_attempts.clear()
    yield lambda **kwargs: TestClient(app, **kwargs)
    server_module._engine = original
    server_module._auth_attempts.clear()


def _register(client: TestClient, username: str, headers: dict[str, str] | None = None):
    # Five register/login attempts a minute per client is the route's own
    # limit; these tests are not about it.
    server_module._auth_attempts.clear()
    return client.post("/v1/auth/register", json={"username": username, "password": PASSWORD}, headers=headers or {})


def _login(client: TestClient, username: str):
    server_module._auth_attempts.clear()
    return client.post("/v1/auth/login", json={"username": username, "password": PASSWORD})


def _api_token(registered) -> dict[str, str]:
    """A bearer header for a non-expiring API token of the user a register call answered.

    What ``POST /v1/auth/tokens`` mints. Not the login token: that one carries
    an expiry, which SQLite hands back naive, and ``get_user_by_token``
    compares it with an aware "now" (a ``TypeError``, so a 500, today).
    """
    raw, _record = asyncio.run(auth_module.create_token_for_user(registered.json()["data"]["id"], "ci"))
    return {"Authorization": f"Bearer {raw}"}


# ---------------------------------------------------------------------------
# 1. POST /v1/auth/register
# ---------------------------------------------------------------------------


class TestRegistrationOnAKeyedApi:
    """With ``HIVE_API_KEY`` set, creating an account is the operator's act: it
    takes the key or an admin's token, from wherever the caller is."""

    def test_register_without_the_key_is_401_and_the_bypass_chain_is_closed(self, api, monkeypatch) -> None:
        monkeypatch.setenv("HIVE_API_KEY", KEY)
        client = api(**ELSEWHERE)
        refused = _register(client, "mallory")
        assert refused.status_code == 401, refused.text
        # No account, so no login, so no token that would be admitted ahead of the key.
        assert _login(client, "mallory").status_code == 401
        assert client.get("/v1/health").json()["data"]["auth_mode"] == "key"

    def test_register_with_the_key_creates_the_first_admin(self, api, monkeypatch) -> None:
        monkeypatch.setenv("HIVE_API_KEY", KEY)
        client = api(**ELSEWHERE)
        created = _register(client, "operator", BEARER)
        assert created.status_code == 201, created.text
        assert created.json()["data"]["role"] == "admin"
        assert _register(api(**ELSEWHERE), "second", {"X-Hive-API-Key": KEY}).json()["data"]["role"] == "user"

    def test_an_admin_token_registers_and_a_plain_user_token_does_not(self, api, monkeypatch) -> None:
        monkeypatch.setenv("HIVE_API_KEY", KEY)
        client = api(**ELSEWHERE)
        operator = _register(client, "operator", BEARER)
        assert operator.status_code == 201
        teammate = _register(client, "teammate", _api_token(operator))  # no key: the admin's token
        assert teammate.status_code == 201 and teammate.json()["data"]["role"] == "user"
        refused = _register(client, "friend-of-teammate", _api_token(teammate))
        assert refused.status_code == 403, refused.text
        assert "admin" in refused.json()["detail"]

    def test_login_stays_open(self, api, monkeypatch) -> None:
        monkeypatch.setenv("HIVE_API_KEY", KEY)
        client = api(**ELSEWHERE)
        assert _register(client, "operator", BEARER).status_code == 201
        login = _login(client, "operator")  # no key: the password is the credential
        assert login.status_code == 200, login.text
        assert login.json()["data"]["token"].startswith("hive_")
        assert _login(client, "nobody").status_code == 401


class TestRegistrationInOpenMode:
    """Without the key nothing authenticates the caller, so an account can only
    be created from the machine itself — the rule the privileged tier applies
    to a click (``_privileged_network_refusal``) plus a loopback peer."""

    def test_the_first_registration_from_this_machine_is_the_admin(self, api) -> None:
        created = _register(api(**LOOPBACK), "owner")
        assert created.status_code == 201, created.text
        assert created.json()["data"]["role"] == "admin"

    def test_registration_from_elsewhere_is_refused_naming_the_fix(self, api) -> None:
        refused = _register(api(**ELSEWHERE), "mallory")
        assert refused.status_code == 403, refused.text
        detail = refused.json()["detail"]
        assert "HIVE_API_KEY" in detail and "127.0.0.1" in detail
        # Nothing was created: the owner still becomes the first admin.
        assert _register(api(**LOOPBACK), "owner").json()["data"]["role"] == "admin"

    def test_an_admin_token_registers_from_elsewhere(self, api) -> None:
        owner = _register(api(**LOOPBACK), "owner")
        created = _register(api(**ELSEWHERE), "teammate", _api_token(owner))
        assert created.status_code == 201 and created.json()["data"]["role"] == "user"

    @pytest.mark.parametrize("peer,expected", [
        (("127.0.0.1", 50000), True),
        (("::1", 50000), True),
        (("203.0.113.9", 50000), False),
        (("testclient", 50000), False),
        (None, False),  # a Unix socket: no peer address, and unknown is not safe
    ])
    def test_client_is_loopback_reads_the_peer_address(self, peer, expected) -> None:
        from starlette.requests import Request

        request = Request({"type": "http", "headers": [], "client": peer})
        assert server_module._client_is_loopback(request) is expected

    def test_a_peer_the_server_cannot_place_is_not_this_machine(self, api) -> None:
        # Starlette's default TestClient peer ("testclient") stands in for any
        # address that is not loopback; Host is loopback so only the peer decides.
        refused = _register(api(base_url="http://127.0.0.1:8000"), "mallory")
        assert refused.status_code == 403, refused.text

    @pytest.mark.parametrize("headers", [
        {"Host": "rebound.example:8000"},  # a DNS-rebound page talking to 127.0.0.1
        {"Origin": "https://elsewhere.example"},  # a cross-site page in the owner's browser
    ])
    def test_a_loopback_peer_under_a_foreign_host_or_origin_is_refused(self, api, headers) -> None:
        refused = _register(api(**LOOPBACK), "mallory", headers)
        assert refused.status_code == 403, refused.text
        assert "HIVE_API_KEY" in refused.json()["detail"]

    def test_an_off_loopback_bind_refuses_even_a_loopback_peer(self, api, monkeypatch) -> None:
        monkeypatch.setenv("NVH_API_BIND_HOST", "0.0.0.0")
        refused = _register(api(**LOOPBACK), "owner")
        assert refused.status_code == 403, refused.text
        assert "127.0.0.1" in refused.json()["detail"]

    def test_the_rate_limit_still_counts_refused_attempts(self, api) -> None:
        client = api(**ELSEWHERE)
        server_module._auth_attempts.clear()
        body = {"username": "mallory", "password": PASSWORD}
        statuses = [
            client.post("/v1/auth/register", json=body).status_code
            for _ in range(server_module.AUTH_RATE_LIMIT + 1)
        ]
        assert statuses == [403] * server_module.AUTH_RATE_LIMIT + [429]


# ---------------------------------------------------------------------------
# 2b. Routes that answered a keyed API without the key
# ---------------------------------------------------------------------------

_NEWLY_KEYED = [
    "/metrics",
    "/v1/metrics",
    "/v1/system/gpu",
    "/v1/system/recommendations",
    "/v1/quota",
    "/v1/quota/alpha",
]


@pytest.fixture()
def no_gpu_probe(monkeypatch):
    """The two system routes answer from a stub: no ``nvidia-smi`` is spawned."""
    monkeypatch.setattr(server_module, "_serialize_gpu_data", lambda: {"gpus": []})
    monkeypatch.setattr(server_module, "_serialize_recommendations", lambda: {"recommendations": []})


class TestRoutesBehindTheKey:
    @pytest.mark.parametrize("path", _NEWLY_KEYED)
    def test_keyed_refuses_a_bare_request_and_accepts_the_key(self, api, monkeypatch, no_gpu_probe, path) -> None:
        monkeypatch.setenv("HIVE_API_KEY", KEY)
        client = api()
        assert client.get(path).status_code == 401, path
        assert client.get(path, headers=BEARER).status_code == 200, path
        assert client.get(path, headers={"X-Hive-API-Key": KEY}).status_code == 200, path

    @pytest.mark.parametrize("path", _NEWLY_KEYED)
    def test_open_mode_is_unchanged(self, api, no_gpu_probe, path) -> None:
        assert api().get(path).status_code == 200, path

    @pytest.mark.parametrize("path", ["/v1/health", "/v1/proxy/health"])
    def test_the_two_health_routes_stay_open_for_monitors(self, api, monkeypatch, path) -> None:
        monkeypatch.setenv("HIVE_API_KEY", KEY)
        assert api().get(path).status_code == 200, path


# ---------------------------------------------------------------------------
# 2a. GET /v1/wizard/profiles/{name}/avatar
# ---------------------------------------------------------------------------


def _user_profile_with_avatar(home: Path | None = None) -> str:
    """Save a user profile ``mine`` and a PNG avatar for it; ``home=None`` is the process home."""
    from nvh.integrations.wizard.profiles import AgentProfile, avatars_dir, save_user_profile

    save_user_profile(AgentProfile(name="mine", title="Mine", description="", system_prompt=""), home_dir=home)
    (avatars_dir(home_dir=home) / "mine.png").write_bytes(_PNG)
    return "/v1/wizard/profiles/mine/avatar"


class TestAvatarRoute:
    def test_home_dir_is_not_the_callers_to_choose(self, api, tmp_path) -> None:
        elsewhere = tmp_path / "elsewhere"
        client = api()
        stock = client.get("/v1/wizard/profiles/wizard/avatar", params={"home_dir": str(elsewhere)})
        assert stock.status_code == 200 and stock.headers["content-type"].startswith("image/svg+xml")
        # Nothing was created under the directory the caller named ...
        assert not elsewhere.exists()
        # ... and a profile planted there is not read.
        url = _user_profile_with_avatar(elsewhere)
        assert client.get(url, params={"home_dir": str(elsewhere)}).status_code == 404

    def test_open_mode_serves_stock_and_user_avatars_without_a_header(self, api) -> None:
        client = api()
        url = _user_profile_with_avatar()
        mine = client.get(url)
        assert mine.status_code == 200 and mine.content == _PNG
        assert mine.headers["cache-control"] == "public, max-age=300"
        assert client.get("/v1/wizard/profiles/wizard/avatar").status_code == 200
        assert client.get("/v1/wizard/profiles/no-such-profile/avatar").status_code == 404

    def test_keyed_serves_the_stock_svg_bare_and_a_user_file_only_with_the_key(self, api, monkeypatch) -> None:
        from nvh.integrations.workspace.storage import nvh_home

        monkeypatch.setenv("HIVE_API_KEY", KEY)
        client = api()
        # An <img> tag cannot send the key. The six stock avatars are constants
        # of the package, so they still load — without touching the profile home.
        stock = client.get("/v1/wizard/profiles/wizard/avatar")
        assert stock.status_code == 200 and stock.content.startswith(b"<svg")
        assert stock.headers["cache-control"] == "public, max-age=300"
        assert not (nvh_home()[0] / "agent-profiles").exists()
        # A saved avatar is user content: the key, as for /v1/outputs/images.
        url = _user_profile_with_avatar()
        assert client.get(url).status_code == 401
        assert client.get("/v1/wizard/profiles/no-such-profile/avatar").status_code == 401
        mine = client.get(url, headers=BEARER)
        assert mine.status_code == 200 and mine.content == _PNG
        assert mine.headers["cache-control"] == "private, max-age=300"
        assert client.get("/v1/wizard/profiles/no-such-profile/avatar", headers=BEARER).status_code == 404


# ---------------------------------------------------------------------------
# 3. POST /v1/smart and kill_process
# ---------------------------------------------------------------------------


@pytest.fixture()
def invoked(monkeypatch):
    """Record what the registry would run; no handler runs for real."""
    calls: list[tuple[str, dict]] = []

    async def _invoke(self, tool, arguments):
        calls.append((tool.name, dict(arguments)))
        return f"ran {tool.name}"

    monkeypatch.setattr(ToolRegistry, "_invoke", _invoke)
    return calls


class TestSmartNeverRunsAConfirmClassAction:
    def test_delete_leaves_the_file_and_answers_the_card(self, api, tmp_path) -> None:
        # The real handler, unpatched: before the fix this file was gone.
        victim = tmp_path / "keep-me.txt"
        victim.write_text("still here", encoding="utf-8")
        resp = api().post("/v1/smart", json={"prompt": f"delete {victim}"})
        assert resp.status_code == 200, resp.text
        assert victim.read_text(encoding="utf-8") == "still here"
        data = resp.json()["data"]
        assert data["type"] == "action" and data["action"] == "delete_file"
        assert data["success"] is False and data["needs_confirmation"] is True
        assert data["arguments"] == {"path": str(victim)}
        assert data["tool"]["name"] == "delete_file" and data["tool"]["safety_class"] == "confirm"
        assert "Tool requires approval: delete_file" in data["output"]

    @pytest.mark.parametrize("prompt,tool,arguments", [
        ("kill 424242", "kill_process", {"pid": 424242}),
        ("kill the process nvh-no-such-process", "kill_process", {"name": "nvh-no-such-process"}),
        ("install left-pad", "pip_install", {"package": "left-pad"}),
        ("move a.txt to b.txt", "move_file", {"source": "a.txt", "destination": "b.txt"}),
        ("download https://example.com/x.bin", "download", {"url": "https://example.com/x.bin"}),
    ])
    def test_every_confirm_phrase_is_a_card_not_a_run(self, api, invoked, prompt, tool, arguments) -> None:
        data = api().post("/v1/smart", json={"prompt": prompt}).json()["data"]
        assert invoked == []
        assert data["needs_confirmation"] is True and data["success"] is False
        assert data["action"] == tool and data["arguments"] == arguments
        assert data["tool"]["safety_class"] == "confirm"

    @pytest.mark.parametrize("prompt,tool", [
        ("open firefox", "open"),
        ("launch calc", "open"),
        ("go to https://example.com", "open"),
        ("new terminal", "open_terminal"),
    ])
    def test_a_program_launching_action_is_a_card_too(self, api, invoked, prompt, tool) -> None:
        """``open`` and ``open_terminal`` are auto-class for the terminal, where the
        person asking typed it. Over HTTP nothing is started."""
        from nvh.core.action_detector import detect_action

        detected = detect_action(prompt)
        if detected is None or detected.tool_name != tool:
            pytest.skip(f"the detector does not map {prompt!r} to {tool} on this build")
        data = api().post("/v1/smart", json={"prompt": prompt}).json()["data"]
        assert invoked == []
        assert data["needs_confirmation"] is True and data["success"] is False
        assert data["action"] == tool and data["tool"]["name"] == tool
        assert f"Tool requires approval: {tool}" in data["output"]

    def test_an_auto_class_action_still_runs(self, api, invoked) -> None:
        data = api().post("/v1/smart", json={"prompt": "show system info"}).json()["data"]
        assert invoked == [("system_info", {})]
        assert data == {"type": "action", "action": "system_info", "output": "ran system_info", "success": True}

    def test_the_detector_flags_exactly_the_tools_the_registry_will_not_run_unasked(self) -> None:
        """``requires_confirm`` (what the CLI and the REPL prompt on) and the
        registry's safety class (what ``/v1/smart`` refuses on) must agree, or one
        surface asks where the other runs."""
        registry = ToolRegistry()
        for pattern, tool_name, _builder, confirm, _description in _ACTION_PATTERNS:
            tool = registry.get(tool_name)
            assert tool is not None, tool_name
            assert confirm == (tool.safety_class != "auto"), (pattern.pattern, tool_name, tool.safety_class)


class _Recorder:
    """Stands in for ``asyncio.create_subprocess_exec`` / ``_shell``: records, runs nothing."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    async def __call__(self, *argv, **kwargs):
        self.calls.append(argv)

        class _Proc:
            returncode = 0

            async def communicate(self):
                return b"", b""

        return _Proc()


class TestKillProcessArgv:
    """A process name is one argument, never shell syntax."""

    @staticmethod
    def _platform(monkeypatch, name: str) -> None:
        # Only the module under test sees the other OS; the event loop keeps the real one.
        monkeypatch.setattr(system_tools, "sys", types.SimpleNamespace(platform=name))

    @pytest.fixture()
    def spawn(self, monkeypatch):
        exec_, shell = _Recorder(), _Recorder()
        monkeypatch.setattr(asyncio, "create_subprocess_exec", exec_)
        monkeypatch.setattr(asyncio, "create_subprocess_shell", shell)
        registry = ToolRegistry(include_system=False, builtins=False)
        system_tools.register_system_tools(registry)
        return registry.get("kill_process").handler, exec_, shell

    def test_posix_name_with_a_quote_is_one_argument(self, spawn, monkeypatch) -> None:
        kill, exec_, shell = spawn
        self._platform(monkeypatch, "linux")
        name = "x'; touch /tmp/nvh-pwned; echo '"
        out = asyncio.run(kill(name=name))
        assert shell.calls == []
        assert exec_.calls == [("pkill", "-f", "--", name)]
        assert name in out  # the "sent kill signal" line, as before

    def test_windows_name_with_a_quote_is_one_argument(self, spawn, monkeypatch) -> None:
        kill, exec_, shell = spawn
        self._platform(monkeypatch, "win32")
        name = 'x.exe" /F & calc.exe & echo "'
        asyncio.run(kill(name=name))
        assert shell.calls == []
        assert exec_.calls == [("taskkill", "/IM", name, "/F")]

    def test_windows_pid_is_one_argument(self, spawn, monkeypatch) -> None:
        kill, exec_, shell = spawn
        self._platform(monkeypatch, "win32")
        out = asyncio.run(kill(pid=424242))
        assert shell.calls == []
        assert exec_.calls == [("taskkill", "/PID", "424242", "/F")]
        assert out == "Killed PID 424242"


# ---------------------------------------------------------------------------
# Review round: what /v1/smart still ran, notify's command line, a relayed request
# ---------------------------------------------------------------------------


class TestSmartRunsOnlyToolsThatLook:
    """The first fix stopped the confirm-class tools. ``notify``, the clipboard
    pair, ``open`` and the rest are ``auto`` for a person at a terminal and were
    still run for whoever posted; the route's agent loop had the whole default
    registry. Now only the look-only allow-list runs unasked, on both branches."""

    @pytest.mark.parametrize("prompt,tool", [
        ("notify me that the build is done", "notify"),
        ("remind me to stretch", "notify"),
        ("show clipboard", "get_clipboard"),
        ("copy this to clipboard", "set_clipboard"),
    ])
    def test_an_action_that_acts_for_the_caller_is_a_card(self, api, invoked, prompt, tool) -> None:
        from nvh.core.action_detector import detect_action

        detected = detect_action(prompt)
        if detected is None or detected.tool_name != tool:
            pytest.skip(f"the detector does not map {prompt!r} to {tool} on this build")
        data = api().post("/v1/smart", json={"prompt": prompt}).json()["data"]
        assert invoked == []
        assert data["needs_confirmation"] is True and data["success"] is False
        assert data["action"] == tool and f"Tool requires approval: {tool}" in data["output"]

    def test_the_registry_runs_unasked_only_what_is_on_the_list(self) -> None:
        tools = server_module._smart_registry(_engine())
        names = {t.name for t in tools.list_tools()}
        auto = {t.name for t in tools.list_tools() if t.safety_class == "auto"}
        assert auto == set(server_module._SMART_RUNS_UNASKED) & names
        for name in (
            "open", "open_terminal", "notify", "get_clipboard", "set_clipboard", "get_env",
            "http_request", "screenshot", "capture_screenshot", "browser_navigate",
            "web_fetch", "search_files", "list_files", "analyze_image", "read_text_from_image",
        ):
            tool = tools.get(name)
            assert tool is None or tool.safety_class == "confirm", name
        # Nothing that already asked first got looser.
        for tool in ToolRegistry().list_tools():
            if tool.safety_class != "auto":
                assert tools.get(tool.name).safety_class == tool.safety_class, tool.name

    def test_an_auto_tool_added_later_asks_first_until_it_is_listed(self) -> None:
        """An allow-list, not a deny-list: every look-only name is a real tool, and
        the list holds nothing that starts, sends or reads secrets."""
        default = {t.name: t for t in ToolRegistry().list_tools()}
        for name in server_module._SMART_RUNS_UNASKED:
            assert name in default and default[name].safety_class == "auto", name
        assert not {"open", "open_terminal", "notify", "get_env", "http_request", "set_clipboard", "get_clipboard"} & set(
            server_module._SMART_RUNS_UNASKED
        )

    def test_the_list_is_exactly_the_tools_that_only_look(self) -> None:
        """Pinned whole, so that adding a name is a decision somebody made here.
        Second review round: ``web_fetch`` reached loopback and metadata
        services for the caller, the two image tools sent any readable file to
        a vision model, and ``search_files`` / ``list_files`` took a pattern
        that walked out of the workspace. None of them runs unasked now."""
        assert set(server_module._SMART_RUNS_UNASKED) == {
            "disk_usage", "docker_ps", "find_files", "list_processes", "pip_list", "process_list",
            "read_file", "system_info", "web_search",
        }

    def test_the_agent_loop_of_the_route_gets_that_registry(self, api, monkeypatch) -> None:
        import nvh.core.agent_loop as agent_loop
        from nvh.cli.repl import _is_task_input

        prompt = "set up a python project in this folder and then open a terminal to run it"
        if not _is_task_input(prompt) or server_module_detects(prompt):
            pytest.skip("this build routes the prompt elsewhere")
        seen: dict = {}

        async def fake_loop(**kwargs):
            seen.update(kwargs)
            raise RuntimeError("stop here")

        monkeypatch.setattr(agent_loop, "run_agent_loop", fake_loop)
        resp = api().post("/v1/smart", json={"prompt": prompt})
        assert resp.status_code in (200, 500), resp.text
        tools = seen.get("tools")
        assert tools is not None, "the loop was called without the route's registry"
        assert tools.enforce_confirmation is True
        for name in ("open", "open_terminal", "notify", "get_env", "http_request"):
            tool = tools.get(name)
            assert tool is None or tool.safety_class == "confirm", name


def server_module_detects(prompt: str) -> bool:
    from nvh.core.action_detector import detect_action

    return detect_action(prompt) is not None


class _SpawnRecorder:
    """Records argv and kwargs of a spawn; ``returncode`` decides whether a fallback runs."""

    def __init__(self, returncode: int = 0) -> None:
        self.calls: list[tuple[tuple, dict]] = []
        self.returncode = returncode

    async def __call__(self, *argv, **kwargs):
        self.calls.append((argv, kwargs))
        code = self.returncode

        class _Proc:
            returncode = code

            async def wait(self):
                return code

            async def communicate(self):
                return b"", b""

        return _Proc()


class TestNotifyNeverBuildsACommand:
    """The title and the message are data. They were pasted into a PowerShell
    script, a cmd line and an AppleScript, so a quote ran whatever followed."""

    TITLE = "x'); Start-Process calc; ('"
    MESSAGE = 'done" & calc.exe & echo "'

    def _notify(self, monkeypatch, platform: str, returncode: int = 0):
        exec_, shell = _SpawnRecorder(returncode), _SpawnRecorder()
        monkeypatch.setattr(asyncio, "create_subprocess_exec", exec_)
        monkeypatch.setattr(asyncio, "create_subprocess_shell", shell)
        monkeypatch.setattr(system_tools, "sys", types.SimpleNamespace(platform=platform))
        registry = ToolRegistry(include_system=False, builtins=False)
        system_tools.register_system_tools(registry)
        asyncio.run(registry.get("notify").handler(title=self.TITLE, message=self.MESSAGE))
        return exec_, shell

    def test_windows_text_travels_in_the_environment_not_the_script(self, monkeypatch) -> None:
        exec_, shell = self._notify(monkeypatch, "win32")
        assert shell.calls == []
        (argv, kwargs), = exec_.calls
        assert argv[:3] == ("powershell", "-NoProfile", "-Command")
        script = argv[3]
        assert self.TITLE not in script and self.MESSAGE not in script
        assert "$env:NVH_NOTIFY_TITLE" in script and "$env:NVH_NOTIFY_MESSAGE" in script
        assert kwargs["env"]["NVH_NOTIFY_TITLE"] == self.TITLE
        assert kwargs["env"]["NVH_NOTIFY_MESSAGE"] == self.MESSAGE

    def test_windows_fallback_is_an_argument_list_too(self, monkeypatch) -> None:
        exec_, shell = self._notify(monkeypatch, "win32", returncode=1)
        assert shell.calls == []
        assert [argv[0] for argv, _ in exec_.calls] == ["powershell", "msg"]
        msg_argv = exec_.calls[1][0]
        assert msg_argv[2] == f"{self.TITLE}: {self.MESSAGE}"

    def test_macos_text_is_argv_of_the_script(self, monkeypatch) -> None:
        exec_, shell = self._notify(monkeypatch, "darwin")
        assert shell.calls == []
        (argv, _kwargs), = exec_.calls
        # ``--`` ends osascript's own options: a title that starts with a dash is text.
        assert argv[0] == "osascript" and argv[-3:] == ("--", self.TITLE, self.MESSAGE)
        assert not any(self.TITLE in part or self.MESSAGE in part for part in argv[1:-2])

    def test_linux_text_cannot_be_read_as_an_option(self, monkeypatch) -> None:
        exec_, shell = self._notify(monkeypatch, "linux")
        assert shell.calls == []
        assert exec_.calls[0][0] == ("notify-send", "--", self.TITLE, self.MESSAGE)


class TestARelayedRequestIsNotThisMachine:
    """An exposed WebUI's Next.js server rewrites ``/api/*`` to the loopback API,
    so an off-box caller arrives as a loopback peer under a loopback Host. What
    gives it away is the forwarding header the proxy stamps."""

    @pytest.mark.parametrize("header", ["X-Forwarded-Host", "X-Forwarded-For", "Forwarded"])
    def test_open_mode_registration_through_a_proxy_is_refused(self, api, header) -> None:
        refused = _register(api(**LOOPBACK), "mallory", {header: "gpu-box.example:3000"})
        assert refused.status_code == 403, refused.text
        # The owner, on the machine, is still the first admin.
        assert _register(api(**LOOPBACK), "owner").json()["data"]["role"] == "admin"

    def test_with_the_key_a_reverse_proxy_is_fine(self, api, monkeypatch) -> None:
        monkeypatch.setenv("HIVE_API_KEY", KEY)
        created = _register(api(**ELSEWHERE), "operator", {**BEARER, "X-Forwarded-For": "198.51.100.7"})
        assert created.status_code == 201, created.text

    def test_the_privileged_check_refuses_a_relayed_request_in_open_mode(self, api, monkeypatch) -> None:
        from starlette.requests import Request

        def request(headers: dict[str, str]) -> Request:
            raw = [(k.lower().encode(), v.encode()) for k, v in {"host": "127.0.0.1:8000", **headers}.items()]
            return Request({"type": "http", "method": "POST", "path": "/", "headers": raw, "client": ("127.0.0.1", 50000)})

        api()  # open mode, engine in place
        assert asyncio.run(server_module._privileged_network_refusal(request({}))) is None
        refusal = asyncio.run(server_module._privileged_network_refusal(request({"x-forwarded-host": "gpu-box:3000"})))
        assert refusal and refusal["refused"] is True and "proxy" in refusal["error"] and "HIVE_API_KEY" in refusal["error"]
        # No bind host on record (a bare ``uvicorn --host 0.0.0.0``): a client on
        # the network that names a loopback Host is not this machine.
        off_box = Request({
            "type": "http", "method": "POST", "path": "/",
            "headers": [(b"host", b"127.0.0.1:8000")], "client": ("203.0.113.9", 50000),
        })
        elsewhere = asyncio.run(server_module._privileged_network_refusal(off_box))
        assert elsewhere and elsewhere["refused"] is True and "not on record" in elsewhere["error"]
        no_peer = Request({"type": "http", "method": "POST", "path": "/", "headers": [(b"host", b"127.0.0.1:8000")]})
        assert asyncio.run(server_module._privileged_network_refusal(no_peer))["refused"] is True
        # Every loopback address is this machine: the rest of 127.0.0.0/8, ::1 and
        # the IPv4-mapped form a dual-stack socket reports.
        for peer in ("127.0.0.1", "127.0.0.2", "::1", "::ffff:127.0.0.1"):
            local = Request({
                "type": "http", "method": "POST", "path": "/",
                "headers": [(b"host", b"127.0.0.1:8000")], "client": (peer, 50000),
            })
            assert asyncio.run(server_module._privileged_network_refusal(local)) is None, peer
        for peer in ("::ffff:203.0.113.9", "10.0.0.5", "not-an-address"):
            remote = Request({
                "type": "http", "method": "POST", "path": "/",
                "headers": [(b"host", b"127.0.0.1:8000")], "client": (peer, 50000),
            })
            assert asyncio.run(server_module._privileged_network_refusal(remote))["refused"] is True, peer
        # The WebUI's rewrite stamps the header with the request's Host, which is
        # empty for an HTTP/1.0 request or a bare ``Host:`` line: present is relayed.
        for headers in ({"x-forwarded-host": ""}, {"x-forwarded-for": ""}, {"forwarded": ""}):
            empty = asyncio.run(server_module._privileged_network_refusal(request(headers)))
            assert empty and empty["refused"] is True, headers
        monkeypatch.setenv("HIVE_API_KEY", KEY)
        assert asyncio.run(server_module._privileged_network_refusal(request({"x-forwarded-host": "gpu-box:3000"}))) is None
        assert asyncio.run(server_module._privileged_network_refusal(request({"x-forwarded-host": ""}))) is None
        # With a key the caller has proved itself, wherever it connects from.
        assert asyncio.run(server_module._privileged_network_refusal(off_box)) is None


# ---------------------------------------------------------------------------
# Second review round: a stream closed with its response, globs held to the workspace
# ---------------------------------------------------------------------------


class TestTheWizardStreamIsClosedWithItsResponse:
    """Starlette leaves a body iterator to the garbage collector. The Wizard's
    stream stores a stopped turn from its close handler, so the response
    closes the iterator itself when it stops sending."""

    def test_the_body_iterator_is_closed_when_sending_stops(self) -> None:
        closed: list[bool] = []

        async def body():
            try:
                yield b"data: one\n\n"
                await asyncio.sleep(3600)
            finally:
                closed.append(True)

        async def run() -> None:
            response = server_module._ClosingStreamingResponse(body(), media_type="text/event-stream")

            async def send(message) -> None:
                if message["type"] == "http.response.body" and message.get("body"):
                    raise OSError("the client went away")

            with pytest.raises(OSError):
                await response.stream_response(send)
            # Here, not after the loop ends: asyncio.run closes leftover generators itself.
            assert closed == [True]

        asyncio.run(run())

    def test_the_wizard_stream_endpoint_uses_it(self) -> None:
        source = Path(server_module.__file__).read_text(encoding="utf-8")
        endpoint = source[source.index('@app.post("/v1/wizard/chat/stream"'):]
        endpoint = endpoint[: endpoint.index('@app.get("/v1/mcp/servers"')]
        assert "return _ClosingStreamingResponse(" in endpoint
        assert "async with aclosing(wizard_chat_stream(" in endpoint


class TestGlobToolsStayInTheWorkspace:
    """``list_files`` and ``search_files`` held their directory to the workspace
    and not what the pattern matched: ``../outside/*`` listed, and searched,
    the folder next door. ``search_files`` reads contents, so it also skips
    the key files ``read_file`` refuses."""

    @pytest.fixture()
    def box(self, tmp_path):
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "next-door.txt").write_text("the secret phrase", encoding="utf-8")
        work = tmp_path / "work"
        work.mkdir()
        (work / "notes.txt").write_text("nothing to see, only a plain phrase", encoding="utf-8")
        (work / ".env").write_text("TOKEN=the secret phrase", encoding="utf-8")
        return ToolRegistry(workspace=str(work), include_system=False, include_mcp=False)

    def test_list_files_does_not_follow_a_pattern_out(self, box) -> None:
        inside = asyncio.run(box.execute("list_files", {"pattern": "*.txt"}))
        assert "notes.txt" in str(inside)
        out = asyncio.run(box.execute("list_files", {"pattern": "../outside/*"}))
        assert "next-door" not in str(out)

    def test_search_files_reads_nothing_outside_and_no_key_file(self, box) -> None:
        inside = asyncio.run(box.execute("search_files", {"query": "plain phrase", "pattern": "*.txt"}))
        assert "notes.txt" in str(inside)
        # ``work/**/../outside/*``: ``**`` also matches no directory at all, so
        # without the hold this reads the folder next door.
        out = asyncio.run(box.execute("search_files", {"query": "secret phrase", "pattern": "../outside/*"}))
        assert "next-door" not in str(out)
        keys = asyncio.run(box.execute("search_files", {"query": "secret phrase", "pattern": ".env"}))
        assert "TOKEN" not in str(keys)

    @pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows opens .env under these spellings")
    @pytest.mark.parametrize("spelling", [".env.", ".env::$DATA", ".ENV"])
    def test_a_key_file_under_another_spelling_is_still_a_key_file(self, box, spelling) -> None:
        """``check_file_read`` compared the typed basename; Windows opens the
        same file with a trailing dot, as a named stream or by its short name."""
        read = asyncio.run(box.execute("read_file", {"path": spelling}))
        assert "TOKEN" not in str(read)
        found = asyncio.run(box.execute("search_files", {"query": "", "pattern": spelling}))
        assert "TOKEN" not in str(found)

    @pytest.mark.skipif(sys.platform.startswith("win"), reason="needs a symlink")
    def test_a_link_to_a_key_file_is_still_a_key_file(self, box) -> None:
        import os

        link = Path(box.workspace) / "settings.txt"
        os.symlink(Path(box.workspace) / ".env", link)
        read = asyncio.run(box.execute("read_file", {"path": "settings.txt"}))
        assert "TOKEN" not in str(read)
        found = asyncio.run(box.execute("search_files", {"query": "secret phrase", "pattern": "*.txt"}))
        assert "TOKEN" not in str(found)

    @pytest.mark.parametrize("tool", ["list_files", "search_files"])
    @pytest.mark.parametrize("pattern", [
        "../outside/*",
        "//attacker-host/share/*",
        # A backslash UNC path is a network path on Windows only; elsewhere it
        # is an odd file name inside the workspace.
        pytest.param(
            chr(92) * 2 + "attacker-host" + chr(92) + "share" + chr(92) + "*",
            marks=pytest.mark.skipif(not sys.platform.startswith("win"), reason="UNC paths are a Windows thing"),
        ),
    ])
    def test_a_pattern_that_points_out_is_refused_before_anything_is_walked(self, box, monkeypatch, tool, pattern) -> None:
        """Dropping the matches afterwards was not enough: the walk is the harm
        (on Windows a UNC pattern signs the server in to the host it names)."""
        import glob

        walked: list[str] = []

        def record(path, recursive=False):
            walked.append(path)
            return iter(())

        monkeypatch.setattr(glob, "iglob", record)
        arguments = {"pattern": pattern} if tool == "list_files" else {"query": "x", "pattern": pattern}
        out = asyncio.run(box.execute(tool, arguments))
        assert walked == []
        assert "Path traversal blocked" in str(out)

    def test_a_path_the_os_cannot_resolve_is_a_refusal_not_a_crash(self, box) -> None:
        """The resolved-name check ran first and raised out of ``execute``; one
        such call from a model ended the whole agent run."""
        # An over-long path: refused. A NUL: refused where the OS call sees it
        # (Python 3.11.0 to 3.11.4 cut the path at the NUL and read the file
        # before it); either way ``execute`` answers and does not raise.
        assert asyncio.run(box.execute("read_file", {"path": "a" * 40000})).success is False
        nul = asyncio.run(box.execute("read_file", {"path": "notes.txt" + chr(0) + "x"}))
        assert nul.success in (True, False) and "TOKEN" not in str(nul)

    def test_listing_stops_at_its_cap_without_checking_every_match(self, box, monkeypatch) -> None:
        """The hold ran over every match before the cap; ``**`` in a large tree
        took tens of seconds on the event loop. It is lazy now."""
        import glob

        checked: list[str] = []

        def endless(pattern, recursive=False):
            for n in range(100_000):
                name = str(Path(box.workspace) / f"f{n}.txt")
                checked.append(name)
                yield name

        monkeypatch.setattr(glob, "iglob", endless)
        out = str(asyncio.run(box.execute("list_files", {"pattern": "**"})))
        assert "f0.txt" in out and "f99.txt" in out and "f100.txt" not in out
        assert "more than 100 matches" in out
        assert len(checked) == 101


class TestSmartLooksUnderTheHomeFolderOnly:
    """``find_files`` and ``disk_usage`` take a place to look. In the route's
    agent loop the caller's prompt chose it: any folder on the machine, and on
    Windows a UNC path that made the server sign in to a host the caller
    named. Over ``/v1/smart`` they look under ``~`` and nowhere else."""

    @pytest.fixture()
    def held(self, monkeypatch):
        seen: list[tuple[str, dict]] = []
        tools = server_module._smart_registry(_engine())
        for name in ("find_files", "disk_usage"):
            tool = tools.get(name)
            assert tool is not None and tool.safety_class == "auto", name
            inner = tool.handler.__wrapped__

            def make(tool_name, original=inner):
                async def record(**kwargs):
                    seen.append((tool_name, kwargs))
                    return "looked"

                return record

            # Swap what the wrapper calls, not the wrapper.
            cell = next(c for c in tool.handler.__closure__ if c.cell_contents is inner)
            cell.cell_contents = make(name)
        return tools, seen

    @pytest.mark.parametrize("tool,argument", [("find_files", "directory"), ("disk_usage", "path")])
    @pytest.mark.parametrize("place", [
        "C:/Users/someone/.ssh", "/etc", "..", "~/../other", chr(92) * 2 + "attacker-host" + chr(92) + "share",
        "//attacker-host/share", "~someone",
    ])
    def test_another_place_is_refused_and_never_looked_at(self, held, tool, argument, place) -> None:
        tools, seen = held
        out = asyncio.run(tools.execute(tool, {argument: place}))
        assert seen == []
        assert "Refused" in str(out) and "home folder" in str(out)

    @pytest.mark.parametrize("tool,argument", [("find_files", "directory"), ("disk_usage", "path")])
    def test_the_home_folder_is_looked_at(self, held, tool, argument) -> None:
        tools, seen = held
        asyncio.run(tools.execute(tool, {argument: "~"}))
        asyncio.run(tools.execute(tool, {}))
        assert [kwargs[argument] for _name, kwargs in seen] == ["~", "~"]

    def test_the_two_tools_are_the_listed_ones_that_take_a_place(self) -> None:
        assert set(server_module._SMART_HOME_ONLY) == {"find_files", "disk_usage"}
        assert set(server_module._SMART_HOME_ONLY) <= set(server_module._SMART_RUNS_UNASKED)
