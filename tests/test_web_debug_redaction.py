"""The Debug Report is masked before it leaves the server.

README.md tells people to press Debug Report and paste the result into an
issue. Until this change ``web/app/api/debug/report/route.ts`` returned raw log
tails, the ``nvh status --deep --json`` output and NVH_HOME / log paths, so a
pasted report carried the account name in every path and any key a log line
happened to hold.

The masking itself is ``web/lib/redact.ts`` and is exercised shape by shape in
``web/lib/redact.test.mjs`` (``cd web && npm test``). What Node cannot see is
the wiring, so these pin it from the checkout, the way
``tests/test_web_surfaces.py`` does: the route has one way out and it goes
through the helper, the modal says once what is masked, and the marker is the
one the Python reports already use.

Hermetic: no Node, no network, no build; every assertion reads a tracked file.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


def _read(rel: str) -> str:
    return (WEB / rel).read_text(encoding="utf-8")


def test_the_route_has_one_exit_and_it_is_the_masked_one() -> None:
    route = _read("app/api/debug/report/route.ts")
    assert "import { redactDeep, redactText } from '@/lib/redact';" in route
    # One response in the whole file: a second, unmasked return could not hide.
    assert route.count("NextResponse.json(") == 1
    assert "return NextResponse.json(redactDeep(report, { homeDirs: knownHomeDirs() }));" in route


def test_command_output_is_masked_before_it_is_cut() -> None:
    """A tail cut by character count can begin inside a home path or a key, a
    fragment no rule recognises. The cut comes after the masking now, and no
    raw ``.slice(-N)`` of command output is left in the route."""
    route = _read("app/api/debug/report/route.ts")
    helper = route.split("function maskedTail(text: string, keep: number): string {", 1)[1].split("\n}", 1)[0]
    # The window is a cut too: its partial first line goes before the masking,
    # or a window that masks down to less than `keep` hands the fragment back.
    assert "let window = text.slice(-LOG_TAIL_CAP_BYTES);" in helper
    assert "const rest = window.slice(window.indexOf('\\n') + 1);" in helper
    # A window that is one long line keeps it instead of going empty.
    assert "if (rest.trim()) window = rest;" in helper
    assert "return redactText(window, { homeDirs: knownHomeDirs() }).slice(-keep);" in helper
    doctor = route.split("async function runDoctor", 1)[1].split("\nfunction ", 1)[0]
    assert doctor.count("maskedTail(") == 6
    for raw_cut in ("stdout.slice(", "stderr.slice(", "'').slice(", "e.message || '').slice("):
        assert raw_cut not in doctor, raw_cut


def test_the_whole_payload_is_masked_not_a_list_of_fields() -> None:
    route = _read("app/api/debug/report/route.ts")
    get = route.split("export async function GET()", 1)[1]
    report = get.split("const report = {", 1)[1].split("\n  };", 1)[0]
    # Every section the modal prints is inside the object that gets masked.
    for section in ("env:", "services:", "logs,", "doctor,", "diagnostics,"):
        assert section in report, section
    # The hints are matched on the raw lines, before anything is masked.
    assert get.index("diagnose(apiProbe, ollamaProbe, logs)") < get.index("redactDeep(")


def test_the_route_hands_the_helper_the_home_directories_it_knows() -> None:
    route = _read("app/api/debug/report/route.ts")
    homes = route.split("function knownHomeDirs()", 1)[1]
    assert "os.homedir()" in homes
    assert "process.env.HOME" in homes
    assert "process.env.USERPROFILE" in homes


def test_the_modal_says_once_what_is_masked() -> None:
    button = " ".join(_read("components/DebugReportButton.tsx").split())
    sentence = (
        "API keys, tokens and passwords are masked as [redacted] and your home folder path "
        "shows as ~. Everything else is as logged, so read it before you post it."
    )
    assert button.count(sentence) == 1
    assert button.count("are masked") == 1


def test_the_page_url_the_modal_adds_is_masked_too() -> None:
    # `?hive_api_key=` is how a key reaches the page (web/lib/api.ts reads it),
    # and the report prints the page URL.
    button = _read("components/DebugReportButton.tsx")
    assert "import { redactText } from '@/lib/redact';" in button
    assert "setPageUrl(redactText(window.location.pathname + window.location.search));" in button
    assert "setPageUrl(window.location" not in button


def test_the_marker_and_the_home_sign_match_the_python_reports() -> None:
    from nvh.integrations.diagnostics import report

    redact = _read("lib/redact.ts")
    assert "export const REDACTED = '[redacted]';" in redact
    # The Python diagnostics report writes the same two things.
    assert report._redact_text("Bearer " + "a1B2" * 6) == "[redacted]"
    assert any(replacement == "~" for _path, replacement in report._path_replacements(None))
    assert redact.count("'$1~'") == 3, "known homes, C:\\Users\\<name> and /home/<name> all become ~"


def test_every_provider_key_shape_the_ui_recognises_is_masked() -> None:
    # The providers page tells keys apart by these prefixes; a shape the UI
    # knows is a shape a log line can hold.
    providers = _read("app/providers/page.tsx")
    redact = _read("lib/redact.ts")
    prefixes = re.findall(r"\[/\^([A-Za-z_-]+)/, '", providers)
    assert {"sk-", "gsk_", "xai-", "AIza", "nvapi-"} <= set(prefixes)
    shapes = redact.split("const KEY_SHAPES", 1)[1].split("].join('|')", 1)[0]
    for prefix in prefixes:
        # sk-proj- / sk-ant- / sk-or- are all covered by the one `sk-` shape.
        stem = "sk-" if prefix.startswith("sk-") else prefix
        assert f"'{stem}[" in shapes or f"'c?{stem}[" in shapes, prefix


HELPERS = {
    # helper module: the .test.mjs that imports it
    "redact": "redact.test.mjs",
}

RUNTIME_IMPORT = re.compile(r"^import\s+(?!type\b)", re.MULTILINE)


def test_the_helper_is_pure_and_has_a_node_test() -> None:
    for helper, test_name in HELPERS.items():
        source = _read(f"lib/{helper}.ts")
        test_file = WEB / "lib" / test_name
        assert test_file.is_file(), test_file
        assert f"from './{helper}.ts'" in test_file.read_text(encoding="utf-8")
        assert "'use client'" not in source
        assert "from '@/" not in source, "the @/ alias is a Next resolution; Node has none"
        assert not RUNTIME_IMPORT.search(source), f"{helper}.ts may only `import type`"


def test_the_node_test_covers_the_two_promises_the_readme_makes() -> None:
    cases = _read("lib/redact.test.mjs")
    assert "test('redaction is idempotent'" in cases
    assert "Each must come back byte-for-byte" in cases
    for shape in ("Authorization: Bearer", "HIVE_API_KEY=", '{"api_key": "abc"', "/home/kiosk", "C:/Users/alice"):
        assert shape in cases, shape
