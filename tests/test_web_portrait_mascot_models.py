"""Three WebUI fixes whose wiring Node cannot see.

1. Create Agent → Generate Portrait could never work for a new agent: the
   modal asked ``POST /v1/wizard/profiles/{name}/avatar/generate`` for a
   portrait before the profile was saved, the route answers 404 for a profile
   that is not on disk, and the modal printed one fixed sentence whatever the
   server said. It also sent no auth headers. The modal now saves first, sends
   the headers ``web/lib/api.ts`` sends, and shows the server's own reason.
2. The mascot's fixed wrapper swallowed clicks in the empty part of its box,
   and on the Models page the sprite sat on the Install buttons at 1200px.
   The wrapper now takes no pointer events and the page keeps out of the
   strip the mascot publishes.
3. A model install is the Models page's own streaming request, not a job, so
   a reload stops the download. The page now says so, and the tab asks first
   for as long as that request is open, whichever nvHive page is showing by
   then. A request that closes without saying how the pull ended is an error
   on the row, and the API passes on a failure Ollama reports inside a 200.

The pure halves live in ``web/lib/agentPortrait.ts``, ``mascotGutter.ts`` and
``modelPulls.ts`` with a ``.test.mjs`` beside each (``cd web && npm test``).
These pin how the components use them, from the checkout, like
``tests/test_web_surfaces.py``.

Hermetic: no Node, no network, no build. Every assertion reads a tracked file,
except the two that run the API's pull relay against a canned Ollama answer.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


def _read(rel: str) -> str:
    return (WEB / rel).read_text(encoding="utf-8")


def _block(source: str, start: str, end: str) -> str:
    """Slice ``source`` from the (unique) ``start`` marker to the next ``end``."""
    assert source.count(start) == 1, f"expected exactly one {start!r}"
    begin = source.index(start)
    stop = source.index(end, begin + len(start))
    return source[begin : stop + len(end)]


# ───────────────────────────────────────────────────────────────────────────
# 1. Create Agent → Generate Portrait
# ───────────────────────────────────────────────────────────────────────────


def test_the_generate_route_still_needs_a_saved_profile() -> None:
    # The reason the modal saves first. If the route ever learns to draw for
    # a draft, the modal's ordering (and this file) can be revisited.
    server = (ROOT / "nvh" / "api" / "server.py").read_text(encoding="utf-8")
    route = server.split("async def wizard_profile_avatar_generate(", 1)[1].split("\n@app.", 1)[0]
    assert "get_profile(name" in route
    assert "status_code=404" in route
    assert "Depends(require_auth)" in route


def test_generate_portrait_saves_the_agent_before_it_asks_for_the_image() -> None:
    modal = _read("components/CreateAgentModal.tsx")
    generate = _block(modal, "const handleGenerate = async () => {", "\n  };\n")
    save = generate.index("await saveAgentProfile(profilePayload());")
    ask = generate.index("/avatar/generate")
    assert save < ask
    # An agent that cannot be saved yet says why instead of asking the server.
    assert generate.index("if (!canSave) {") < save
    # Save Agent and Generate Portrait send the same profile.
    assert modal.count("saveAgentProfile(profilePayload())") == 2


def test_the_generate_call_sends_the_auth_headers_the_rest_of_the_app_sends() -> None:
    modal = _read("components/CreateAgentModal.tsx")
    generate = _block(modal, "const handleGenerate = async () => {", "\n  };\n")
    assert "headers: { 'Content-Type': 'application/json', ...getApiAuthHeaders() }," in generate


def test_the_modal_sends_the_key_through_the_one_reader_in_api_ts() -> None:
    # The portrait call used to go out with no credential; it now spreads the
    # headers lib/api.ts builds for every other call, not a second copy of the rule.
    api = _read("lib/api.ts")
    assert "export function getApiAuthHeaders(): Record<string, string> {" in api
    modal = _read("components/CreateAgentModal.tsx")
    assert "getApiAuthHeaders," in modal and "...getApiAuthHeaders() }" in modal
    assert "getApiAuthHeadersLocal" not in modal and "sessionStorage" not in modal
    assert "apiKeyHeaders" not in _read("lib/agentPortrait.ts")


def test_an_avatar_that_is_already_a_url_is_left_alone() -> None:
    # A picked file's data:/blob: preview got the API base in front of it and never rendered.
    api = _read("lib/api.ts")
    assert "if (/^(https?:|data:|blob:)/.test(profile.avatar)) {" in api


def test_a_refusal_shows_the_servers_reason_not_one_fixed_sentence() -> None:
    modal = _read("components/CreateAgentModal.tsx")
    generate = _block(modal, "const handleGenerate = async () => {", "\n  };\n")
    assert "portraitRefusal(" in generate
    for field in ("status: res.status", "detail: env?.detail", "error: data.error", "backend: data.backend"):
        assert field in generate, field
    # The fixed sentence is only the fallback for an answer with no words.
    assert "fallback: AVATAR_GENERATE_FALLBACK" in generate
    assert "data.hint || data.error || AVATAR_GENERATE_FALLBACK" not in modal
    # A 401 / 404 body is `{detail}`, and a proxy's may not be JSON at all.
    assert "await res.json().catch(() => null)" in generate
    assert "res.ok && data.ok" in generate

    reasons = _read("lib/agentPortrait.ts")
    for kind in ("'unauthorized'", "'profile_missing'", "'no_backend'", "'failed'"):
        assert kind in reasons, kind


def test_an_agent_saved_by_generate_is_not_left_behind() -> None:
    modal = _read("components/CreateAgentModal.tsx")
    # The name cannot change once the agent is on disk under it.
    assert "readOnly={savedSlug !== null}" in modal
    # Closing without Save Agent still tells the caller the agent exists.
    close = _block(modal, "const close = () => {", "\n  };\n")
    assert "if (savedSlug) onCreated?.(savedSlug);" in close
    assert modal.count("onClick={close}") == 2
    assert "if (e.target === e.currentTarget) close();" in modal
    assert "{savedSlug ? 'Close' : 'Cancel'}" in modal


def test_a_picked_file_never_follows_the_modal_to_the_next_agent() -> None:
    modal = _read("components/CreateAgentModal.tsx")
    reset = _block(modal, "  useEffect(() => {\n    if (!open) return;", "}, [open]);")
    assert "pendingUpload.current = null;" in reset
    assert "setSavedSlug(null);" in reset
    # A drawn portrait is the one on disk; an earlier pick must not replace it.
    generate = _block(modal, "const handleGenerate = async () => {", "\n  };\n")
    drawn = generate.split("if (res.ok && data.ok) {", 1)[1].split("} else {", 1)[0]
    assert "pendingUpload.current = null;" in drawn


# ───────────────────────────────────────────────────────────────────────────
# 2. The mascot never blocks a click
# ───────────────────────────────────────────────────────────────────────────


def test_only_the_bubble_and_the_sprite_take_pointer_events() -> None:
    mascot = _read("components/Mascot.tsx")
    assert 'className="pointer-events-none flex flex-col items-end"' in mascot
    assert 'className="pointer-events-auto mb-2 flex items-start gap-2' in mascot
    assert '<div className="pointer-events-auto relative" onKeyDown={onWidgetKeyDown}>' in mascot


def test_the_mascot_keeps_its_place_and_its_layer() -> None:
    mascot = _read("components/Mascot.tsx")
    assert "export const MASCOT_Z_INDEX = 39;" in mascot
    corner = _block(mascot, "const CORNER: React.CSSProperties = {", "};")
    assert "position: 'fixed'" in corner
    assert "right: MASCOT_RIGHT_OFFSET," in corner
    assert "bottom: '7.5rem'," in corner
    assert "zIndex: MASCOT_Z_INDEX," in corner
    assert "export const MASCOT_RIGHT_OFFSET = '0.75rem';" in _read("lib/mascotGutter.ts")


def test_the_mascot_publishes_the_strip_it_stands_in() -> None:
    mascot = _read("components/Mascot.tsx")
    assert "const widgetWidth = hidden ? MASCOT_HIDDEN_DOT_PX : manifest.frameWidth;" in mascot
    assert "root.style.setProperty(MASCOT_GUTTER_VAR, mascotGutter(widgetWidth));" in mascot
    assert "root.style.removeProperty(MASCOT_GUTTER_VAR);" in mascot
    # The hook sits above the early return, or React's hook order breaks.
    assert mascot.index("root.style.setProperty(MASCOT_GUTTER_VAR") < mascot.index("if (!mounted) return null;")


def test_the_models_page_keeps_its_buttons_out_of_the_strip() -> None:
    page = _read("app/models/page.tsx")
    column = _block(page, '<div\n        className="mx-auto max-w-5xl space-y-8 p-6"', ">")
    # The two lengths are the classes beside them: max-w-5xl is 64rem, p-6 is 1.5rem.
    assert "style={{ paddingRight: clearOfMascotPadding({ maxWidth: '64rem', basePadding: '1.5rem' }) }}" in column


# ───────────────────────────────────────────────────────────────────────────
# 3. A model install says what leaving does
# ───────────────────────────────────────────────────────────────────────────


def test_a_pull_is_still_a_streaming_request_with_no_job_behind_it() -> None:
    # The premise of the note and the prompt. When pulls become jobs (0.48)
    # both go, and docs/MODELS.md can say the bar survives navigation.
    api = _read("lib/api.ts")
    pull = _block(api, "export function pullModelStream(", "\n}\n")
    assert "/v1/ollama/pull" in pull
    assert "res.body.getReader()" in pull
    assert "watchInstallJob" not in pull
    page = _read("app/models/page.tsx")
    assert "const [pulls, setPulls] = useState<Record<string, PullState>>({});" in page


def test_the_tab_asks_before_a_reload_for_as_long_as_a_pull_is_open() -> None:
    # The prompt belongs to the request, not to the page: opening another
    # nvHive page unmounts the Models page while the download carries on, and
    # a page effect took the prompt away with it.
    api = _read("lib/api.ts")
    guard = _block(api, "const openPulls = openPullCounter({", "\n});\n")
    assert "window.addEventListener('beforeunload', askBeforeUnload);" in guard
    assert "window.removeEventListener('beforeunload', askBeforeUnload);" in guard
    pull = _block(api, "export function pullModelStream(", "\n}\n")
    # Counted before the request goes out, and given back however it ends:
    # complete, error, Cancel, or the connection closing.
    assert pull.index("const pullEnded = openPulls.opened();") < pull.index("await fetch(")
    assert "pullEnded();" in pull.split("} finally {", 1)[1]
    # The counting rule and the listener are the Node-tested ones.
    assert "import { PULL_ENDED_EARLY_MESSAGE, askBeforeUnload, openPullCounter } from './modelPulls';" in api
    # The page neither adds the listener nor decides when a pull is live.
    page = _read("app/models/page.tsx")
    assert "beforeunload" not in page
    assert "hasLivePull" not in page


def test_a_request_that_closes_without_a_last_event_is_an_error_on_the_row() -> None:
    # The bar and its "keep this tab open" note stayed up for a download that
    # had stopped: the stream ended with neither `complete` nor `error`.
    api = _read("lib/api.ts")
    pull = _block(api, "export function pullModelStream(", "\n}\n")
    assert "let terminal = false;" in pull
    assert "if (event === 'error') {\n            terminal = true;" in pull
    assert "} else if (event === 'complete') {\n            terminal = true;" in pull
    # After the read loop, and never for a pull the person cancelled.
    after_loop = pull.split("for (;;) {", 1)[1]
    assert "if (!terminal && !controller.signal.aborted) cb.onError?.(PULL_ENDED_EARLY_MESSAGE);" in after_loop
    # An error event with no words would read as "no error" on the row.
    assert "cb.onError?.(parsed.error || 'pull failed');" in pull
    # onError is what swaps the bar and the note for the red line.
    page = _read("app/models/page.tsx")
    assert "status: 'error', error: message" in page
    assert "export const PULL_ENDED_EARLY_MESSAGE =" in _read("lib/modelPulls.ts")


async def _relay(monkeypatch: pytest.MonkeyPatch, ollama_lines: list[dict]) -> list[tuple[str, dict]]:
    """What ``POST /v1/ollama/pull`` streams when Ollama answers 200 with ``ollama_lines``."""
    import json

    import httpx

    import nvh.api.server as server

    body = "".join(json.dumps(line) + "\n" for line in ollama_lines)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=body))
    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=transport, **kw))

    events: list[tuple[str, dict]] = []
    async for frame in server._ollama_pull_stream("llama3.1:8b"):
        head, data = frame.decode().strip().split("\n", 1)
        events.append((head.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


async def test_a_failure_ollama_reports_inside_a_200_ends_the_stream_as_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An unknown tag, a full disk, a registry that gave up: Ollama says so in
    # a last line carrying "error". It went out as one more progress event.
    events = await _relay(monkeypatch, [
        {"status": "pulling manifest"},
        {"error": "pull model manifest: file does not exist"},
        {"status": "a line after the error is never relayed"},
    ])
    assert [name for name, _ in events] == ["progress", "error"]
    assert events[-1][1] == {"error": "pull model manifest: file does not exist"}


async def test_a_pull_that_succeeds_still_ends_in_complete(monkeypatch: pytest.MonkeyPatch) -> None:
    events = await _relay(monkeypatch, [
        {"status": "pulling manifest"},
        {"status": "pulling 6a0746a1ec1a", "completed": 50, "total": 200},
        {"status": "success"},
    ])
    assert [name for name, _ in events] == ["progress", "progress", "complete"]
    assert events[1][1]["percent"] == 25.0
    assert events[-1][1] == {"status": "success", "model": "llama3.1:8b"}


def test_the_progress_bar_says_what_leaving_does() -> None:
    page = _read("app/models/page.tsx")
    assert page.count("{PULL_STAYS_WITH_TAB_NOTE}") == 1
    # Under the bar, in the branch that is not the error.
    bar = page.split("{pull.error ? (", 1)[1].split(")}", 1)[0]
    assert "{PULL_STAYS_WITH_TAB_NOTE}" in bar
    note = _read("lib/modelPulls.ts")
    assert "Keep this tab open until it finishes." in note
    assert "reloading or closing the tab stops it." in note


# ───────────────────────────────────────────────────────────────────────────
# Each pure helper has a Node test beside it and stays importable by Node
# ───────────────────────────────────────────────────────────────────────────

HELPERS = {
    # helper module: the .test.mjs that imports it
    "agentPortrait": "agentPortrait.test.mjs",
    "mascotGutter": "mascotGutter.test.mjs",
    "modelPulls": "modelPulls.test.mjs",
}

RUNTIME_IMPORT = re.compile(r"^import\s+(?!type\b)", re.MULTILINE)


@pytest.mark.parametrize("helper", sorted(HELPERS))
def test_pure_helper_has_a_node_test_and_imports_nothing_node_cannot_resolve(helper: str) -> None:
    source = _read(f"lib/{helper}.ts")
    test_file = WEB / "lib" / HELPERS[helper]
    assert test_file.is_file(), test_file
    assert f"from './{helper}.ts'" in test_file.read_text(encoding="utf-8")
    assert "'use client'" not in source
    assert "from 'react'" not in source
    assert "from '@/" not in source, "the @/ alias is a Next resolution; Node has none"
    assert not RUNTIME_IMPORT.search(source), f"{helper}.ts may only `import type`"
