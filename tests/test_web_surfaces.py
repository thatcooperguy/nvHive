"""The 0.46 web surfaces keep the shape the docs describe.

Wave C of the 0.46 adds changed only the browser: the Wizard chat moved from
``web/components/WizardChat.tsx`` to ``web/components/chat/WizardThread.tsx``
and grew a question card, a plan line and an inline image render; ``/vault``
gained the notes list; the session cost pill replaced the chat page's budget
pill and the layout's age pill; ``/schedules`` arrived with a sidebar entry.
Wave D added the composer's hold-to-talk mic and Read-aloud toggle and the
``nvh launch`` line on the ``/integrations`` snippet.
Every one of those is a literal a page must keep, a file that must (or must
not) exist, or a wiring rule between two files — none of which ``npx tsc
--noEmit`` or ``node --test`` can express.

web/ has no Python runner, so — like ``tests/test_web_mascot_refusal.py`` —
these pin the source contract from the repository checkout. Hermetic: no
Node, no network, no build; every assertion is a read of a tracked file.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
DOCS = ROOT / "docs"


def _read(rel: str) -> str:
    return (WEB / rel).read_text(encoding="utf-8")


def _doc(name: str) -> str:
    return (DOCS / name).read_text(encoding="utf-8")


def _block(source: str, start: str, end: str) -> str:
    """Slice ``source`` from the (unique) ``start`` marker to the next ``end``."""
    assert source.count(start) == 1, f"expected exactly one {start!r}"
    begin = source.index(start)
    stop = source.index(end, begin + len(start))
    return source[begin : stop + len(end)]


def _web_sources() -> list[Path]:
    files: list[Path] = []
    for folder in ("app", "components", "lib"):
        for suffix in ("*.ts", "*.tsx"):
            files.extend((WEB / folder).rglob(suffix))
    return sorted(files)


# ───────────────────────────────────────────────────────────────────────────
# C1a: the extraction — one thread component, no importer of the old path
# ───────────────────────────────────────────────────────────────────────────


def test_wizard_page_mounts_the_extracted_thread() -> None:
    """0.47 S2: the one chat home. `/` mounts the thread as its default mode and
    `/wizard` is a one-release redirect that renames `?conversation=` to `?c=`."""
    page = _read("app/page.tsx")
    assert "import WizardThread from '@/components/chat/WizardThread';" in page
    assert '<WizardThread key={wizardThread.key} conversationParam="c" />' in page
    # The thread's key is its own state (web/lib/wizardThreadKey.ts): keyed on the
    # active conversation id, the thread remounted the moment it created its
    # conversation and the first answer a new user asked for vanished mid-stream.
    assert "key={activeConvId" not in page
    assert "useReducer(reduceThreadKey, initialThreadKey)" in page
    assert "dispatchWizardThread({ type: 'adopt', id })" in page
    helper = _read("lib/wizardThreadKey.ts")
    assert "case 'adopt':" in helper and (WEB / "lib" / "wizardThreadKey.test.mjs").is_file()
    assert "useState<ChatMode>('wizard')" in page, "the Wizard is the default mode"
    stub = _read("app/wizard/page.tsx")
    assert "WizardThread" not in stub and "router.replace(" in stub and "params.set('c', id)" in stub
    assert (WEB / "components" / "chat" / "WizardThread.tsx").is_file()
    assert not (WEB / "components" / "WizardChat.tsx").exists(), (
        "WizardChat.tsx was replaced by components/chat/WizardThread.tsx; a "
        "second copy would drift"
    )


def test_no_web_file_imports_the_retired_wizard_chat_path() -> None:
    offenders = [
        str(path.relative_to(WEB))
        for path in _web_sources()
        if "'@/components/WizardChat'" in path.read_text(encoding="utf-8")
    ]
    assert offenders == [], offenders


def test_thread_resumes_from_either_conversation_param() -> None:
    thread = _read("components/chat/WizardThread.tsx")
    # The literal tests/test_chat_history.py pins, plus the merged-surface twin.
    assert "searchParams?.get('conversation')" in thread
    assert "searchParams?.get('c')" in thread
    assert "conversationParam" in thread


# ───────────────────────────────────────────────────────────────────────────
# C2a: the question card is answered in the chat, never executed
# ───────────────────────────────────────────────────────────────────────────


def test_question_card_never_reaches_the_execute_route() -> None:
    card = _read("components/chat/ToolCard.tsx")
    assert "isQuestionCall(call)" in card, "the card must branch on the predicate, not merely import it"
    assert "executeWizardTool" not in card, "the card renders; the thread runs"

    thread = _read("components/chat/WizardThread.tsx")
    run_tool = thread[thread.index("const runTool = async (") :]
    run_tool = run_tool[: run_tool.index("executeWizardTool(")]
    assert "if (isQuestionCall(call)) return;" in run_tool, (
        "runTool must early-return for a question before anything is POSTed"
    )


def test_answer_question_folds_the_outcome_into_history() -> None:
    thread = _read("components/chat/WizardThread.tsx")
    answer = _block(thread, "const answerQuestion = (", "\n  };\n")
    assert "historyPatch: {" in answer
    assert "status: 'answered'" in answer
    assert "send({" in answer

    assert "const send = async (opts: SendOptions = {}) =>" in thread
    assert "opts.historyPatch" in thread
    # The fold itself: the request history is built from the patched list and
    # the same patch is committed to state; the function lives in
    # lib/privileged.ts under a node row, not as a private helper here.
    send = thread[thread.index("const send = async (opts: SendOptions = {}) =>") :]
    assert "const source = patch ? applyHistoryPatch(messages, patch) : messages;" in send
    assert "if (patch) setMessages(prev => applyHistoryPatch(prev, patch));" in send
    assert "function applyHistoryPatch(" not in thread
    # An answer (or `?starter=` text) never runs as a slash command: only the
    # composer issues those — a `/dev/nvme0n1` choice is a path, not a command.
    assert "if (fromComposer && typed.startsWith('/'))" in send

    privileged = _read("lib/privileged.ts")
    assert "export const QUESTION_SKIPPED_NOTE = 'skipped by the user; not answered';" in privileged
    assert "'answered'" in _block(privileged, "export type ToolCardStatus =", ";\n")
    assert "export function applyHistoryPatch<" in privileged


def test_mascot_reads_safety_class_and_names_the_question_bubble() -> None:
    mascot = _read("lib/mascot.ts")
    shape = _block(mascot, "export interface MascotEventLike {", "\n}\n")
    assert "safety_class" in shape

    derive = _block(mascot, "export function deriveMascotState(", "\n}\n")
    tool_call_arm = derive[derive.index("case 'tool_call':") :]
    tool_call_arm = tool_call_arm[: tool_call_arm.index("case 'tool_result':")]
    assert "safety_class" in tool_call_arm, (
        "a confirm or privileged tool_call must not move the sprite to working"
    )

    assert re.search(
        r"export\s+(?:const\s+MASCOT_ASKING_QUESTION_LABEL\b|\{[^}]*\bMASCOT_ASKING_QUESTION_LABEL\b[^}]*\})",
        mascot,
    ), "mascot.ts must export MASCOT_ASKING_QUESTION_LABEL (directly or as a re-export)"

    rules = _read("lib/mascotRules.ts")
    label = re.search(r"export const MASCOT_ASKING_QUESTION_LABEL = '([^']+)';", rules)
    assert label and label.group(1) == "the Wizard has a question for you"
    assert label.group(1) in _doc("MASCOT.md")


def test_thread_wires_the_question_bubble_and_the_proposing_line() -> None:
    thread = _read("components/chat/WizardThread.tsx")
    surface = _block(thread, "const surfaceConfirmCards = (", "\n  };\n")
    assert "mascotAskingLabel(classes, calls.map(c => c.name))" in surface
    assert "id: `question:${messageId}`" in surface
    stream = thread[thread.index("case 'tool_call':") :]
    stream = stream[: stream.index("case 'tool_result':")]
    assert "proposing ${event.name}" in stream
    assert "event.safety_class" in stream


def test_tool_card_renders_the_plan_line_the_image_and_the_vault_link() -> None:
    card = _read("components/chat/ToolCard.tsx")
    assert "plan: {planLine}" in card
    assert "<GeneratedImage" in card
    assert "fetchApiBlob(image.url)" in card
    assert "vaultNoteHref(saved.id)" in card
    # Answer is disabled, not swallowed, while a turn streams.
    assert "disabled={!answer || busy}" in card
    assert "busy: sending" in _read("components/chat/WizardThread.tsx")


def test_deferred_notes_translate_the_reason() -> None:
    assert "deferredReasonLabel(" in _read("components/chat/DeferredToolNotes.tsx")


def test_clear_drops_both_conversation_spellings() -> None:
    thread = _read("components/chat/WizardThread.tsx")
    clear = _block(thread, "case 'clear':", "return true;")
    assert "url.searchParams.delete('conversation');" in clear
    assert "url.searchParams.delete('c');" in clear


def test_create_agent_modal_names_both_image_backends() -> None:
    modal = _read("components/CreateAgentModal.tsx")
    assert "no NVIDIA API key, no local ComfyUI" in modal
    assert "ComfyUI portrait generation isn" not in modal
    # The avatar route sends `plan` as the summary string, not an object.
    assert "typeof data.plan === 'string'" in modal


# ───────────────────────────────────────────────────────────────────────────
# C2c: one pill — the budget pill and the age pill are gone
# ───────────────────────────────────────────────────────────────────────────


def test_session_cost_pill_replaces_the_budget_and_age_pills() -> None:
    assert "export { default } from './SessionCostPill';" in _read("components/SessionAgePill.tsx")
    assert (WEB / "components" / "SessionCostPill.tsx").is_file()

    chat_page = _read("app/page.tsx")
    assert "BudgetPill" not in chat_page
    assert "<SessionCostPill" in chat_page

    rules = _read("lib/sessionCost.ts")
    assert "'nvh_session_started_at'" in rules, "the pill keeps the age pill's sessionStorage anchor"

    settings = _read("app/settings/page.tsx")
    assert "Hourly desktop rate" in settings
    assert "SESSION_COST_RATE_COMMAND" in settings

    pill = _read("components/SessionCostPill.tsx")
    assert "getBudgetStatus(start)" in pill, "the pill asks for the ledger since this tab opened"
    assert "sessionCostFromStatus(" in pill


# ───────────────────────────────────────────────────────────────────────────
# C3: schedules page, sidebar entry, setup filter, integrations snippet
# ───────────────────────────────────────────────────────────────────────────


def test_sidebar_links_the_schedules_page() -> None:
    sidebar = _read("components/Sidebar.tsx")
    nav = _block(sidebar, "const BOTTOM_NAV = [", "\n];")
    assert "href: '/schedules'" in nav


def test_sidebar_shows_five_destinations_and_groups_the_operator_pages() -> None:
    """0.47 S1 (SIMPLIFY design §2): five everyday destinations plus a Settings group.
    Hidden is not removed — every route keeps a link, so the Atohi rule holds."""
    sidebar = _read("components/Sidebar.tsx")
    nav = _block(sidebar, "const BOTTOM_NAV = [", "\n];")
    settings = _block(sidebar, "const SETTINGS_NAV = [", "\n];")
    assert re.findall(r"href: '([^']+)'", nav) == ["/", "/models", "/agents", "/vault", "/schedules"]
    assert re.findall(r"href: '([^']+)'", settings) == [
        "/setup", "/providers", "/integrations", "/system", "/analytics", "/settings",
    ]
    assert "SETTINGS_NAV.some(item => pathname.startsWith(item.href))" in sidebar
    palette = _read("components/CommandPalette.tsx")
    for action in ("nav-chat", "nav-models", "nav-agents", "nav-vault", "nav-schedules", "nav-setup"):
        assert f"id: '{action}'" in palette, action
    modals = _read("components/GlobalModals.tsx")
    for action in ("nav-chat", "nav-models", "nav-agents", "nav-vault", "nav-schedules", "nav-setup"):
        assert f"case '{action}':" in modals, action


def test_schedules_page_offers_ask_and_convene_only() -> None:
    page_path = WEB / "app" / "schedules" / "page.tsx"
    assert page_path.is_file()
    page = page_path.read_text(encoding="utf-8")
    values = set(re.findall(r'<option value="([^"]*)"', page))
    assert {"ask", "convene"} <= values
    assert "do" not in values, "do-mode schedules are CLI-only; the API runner refuses them"
    assert "'/?c='" in page, "threads open on the one chat home (0.47)"


def test_schedules_live_panel_tells_a_lost_watcher_from_a_failed_job() -> None:
    page = _read("app/schedules/page.tsx")
    assert "onError: (message, job) =>" in page, "a polling failure (no job) is not a failed job"
    assert "lostContact" in page
    assert "Reconnect" in page


def test_setup_page_lists_install_jobs_only() -> None:
    assert "exclude_kind: 'schedule-run'" in _read("app/setup/page.tsx")


def test_integrations_page_shows_the_standard_path_snippet() -> None:
    page = _read("app/integrations/page.tsx")
    assert "OPENAI_BASE_URL=http://127.0.0.1:8000/v1\n" in page
    assert "ANTHROPIC_BASE_URL=http://127.0.0.1:8000/v1/anthropic" in page


def test_schedule_mode_type_has_no_do() -> None:
    types = _read("lib/types.ts")
    match = re.search(r"export type ScheduleMode = ([^;]+);", types)
    assert match, "types.ts must export ScheduleMode"
    assert "'ask'" in match.group(1) and "'convene'" in match.group(1)
    assert "'do'" not in match.group(1)


# ───────────────────────────────────────────────────────────────────────────
# C2b: the vault page derives its folders from the server
# ───────────────────────────────────────────────────────────────────────────


def test_vault_page_has_no_hand_typed_folder_list() -> None:
    page = _read("app/vault/page.tsx")
    assert "const CATEGORIES" not in page
    assert "categoriesFromStatus(" in page
    assert "listVaultNotes(" in page
    assert "deleteVaultNote(" in page
    assert "useSearchParams()" in page
    # The deep link scrolls only to a rendered row; a hidden one is revealed first.
    assert "visibleNotes.some(note => note.id === deepLinkId)" in page


# ───────────────────────────────────────────────────────────────────────────
# Every new pure helper has a Node test beside it and stays importable by Node
# ───────────────────────────────────────────────────────────────────────────

NEW_PURE_HELPERS = {
    # helper module: the .test.mjs that imports it
    "apiShapes": "apiShapes.test.mjs",
    "mascotRules": "mascot.test.mjs",
    "vaultNotes": "vaultNotes.test.mjs",
    "sessionCost": "sessionCost.test.mjs",
    "schedules": "schedules.test.mjs",
    "voice": "voice.test.mjs",
    "firstRun": "firstRun.test.mjs",
}

RUNTIME_IMPORT = re.compile(r"^import\s+(?!type\b)", re.MULTILINE)


@pytest.mark.parametrize("helper", sorted(NEW_PURE_HELPERS))
def test_new_pure_helper_has_a_node_test(helper: str) -> None:
    source = WEB / "lib" / f"{helper}.ts"
    test_file = WEB / "lib" / NEW_PURE_HELPERS[helper]
    assert source.is_file(), source
    assert test_file.is_file(), test_file
    assert f"from './{helper}.ts'" in test_file.read_text(encoding="utf-8"), (
        f"{test_file.name} must import {helper}.ts by explicit extension"
    )


@pytest.mark.parametrize("helper", sorted(NEW_PURE_HELPERS))
def test_new_pure_helper_imports_nothing_node_cannot_resolve(helper: str) -> None:
    source = _read(f"lib/{helper}.ts")
    assert "'use client'" not in source
    assert "from 'react'" not in source
    assert "from 'next" not in source
    assert "from '@/" not in source, "the @/ alias is a Next resolution; Node has none"
    assert not RUNTIME_IMPORT.search(source), (
        f"{helper}.ts may only `import type`: a runtime import of another .ts "
        "module fails either tsc (.ts extension) or Node (extensionless)"
    )


# ───────────────────────────────────────────────────────────────────────────
# The docs describe what shipped
# ───────────────────────────────────────────────────────────────────────────


def test_webui_doc_names_the_new_surfaces() -> None:
    webui = _doc("WEBUI.md")
    assert "`/schedules`" in webui
    assert "/v1/vault/notes" in webui
    assert "question card" in webui
    assert "npm test" in webui
    assert "components/chat/WizardThread.tsx" in webui


def test_mascot_doc_describes_the_question_rows() -> None:
    mascot = _doc("MASCOT.md")
    assert "question_pending" in mascot
    assert "`safety_class`" in mascot
    assert "WizardThread" in mascot
    assert "WizardChat" not in mascot


def test_testing_doc_lists_the_web_checks() -> None:
    testing = _doc("TESTING.md")
    assert "test_web_surfaces.py" in testing
    assert "node --test lib/*.test.mjs" in testing


# ───────────────────────────────────────────────────────────────────────────
# D1: voice in the composer — inserted, never sent; the browser speaks
# ───────────────────────────────────────────────────────────────────────────


def test_composer_mounts_the_mic_and_inserts_the_transcript() -> None:
    thread = _read("components/chat/WizardThread.tsx")
    assert "import VoiceButton from '@/components/VoiceButton';" in thread
    assert "import { transcriptInsertion } from '@/lib/voice';" in thread
    assert "<VoiceButton" in thread and "onTranscript={handleTranscript}" in thread
    assert "onSpaceTap={handleSpaceTap}" in thread, "a Space tap types its space; only a hold records"
    handler = _block(thread, "const handleTranscript = (text: string) => {", "\n  };\n")
    assert "setDraft(prev => transcriptInsertion(prev, text));" in handler
    assert "send(" not in handler, "a transcript is inserted into the draft, never sent"


def test_read_aloud_speaks_the_finished_answer_once() -> None:
    thread = _read("components/chat/WizardThread.tsx")
    assert "import ReadAloudToggle, { useReadAloud } from '@/components/ReadAloudToggle';" in thread
    assert "<ReadAloudToggle readAloud={readAloud} />" in thread
    assert thread.count("readAloud.speak(") == 1, "spoken once, from the done branch only"
    done = thread[thread.index("case 'done':") :]
    done = done[: done.index("case 'error': {")]
    assert "readAloud.speak(event.answer)" in done, "the server's final text, never the tokens"


def test_voice_button_records_in_the_browser_and_never_sends() -> None:
    button = _read("components/VoiceButton.tsx")
    assert "new MediaRecorder(" in button and "MediaRecorder.isTypeSupported(" in button
    assert "navigator.mediaDevices.getUserMedia(" in button
    assert "window.isSecureContext" in button, "the mic renders only in a secure context"
    assert "pickRecorderMime(" in button and "voicePlan(" in button
    assert "VOICE_MAX_RECORDING_MS" in button
    assert 'aria-label="Hold to talk"' in button
    assert "sayMascotTip(VOICE_LISTENING_TIP" in button and "dismissMascotTip()" in button
    assert "setMascotState(" not in button, "recording is a tip only; the sprite is the stream's"
    assert "send(" not in button, "the button hands the transcript up; the user sends"
    assert "createObjectURL" not in button and "localStorage" not in button, "audio is never stored"
    # GET /v1/voice/status spells the in-flight job `download_job_id` (nvh/api/routes/voice.py
    # `_status_payload`, pinned by tests/test_voice.py); the button must read that key.
    assert "status.download_job_id" in button and "status.job_id" not in button
    assert "VOICE_SPACE_HOLD_MS" in button and "onSpaceTap" in button, "Space records on a hold; a tap types"
    assert "transcriptStatusLine(" in button, "the status line's wording lives in lib/voice.ts"
    types_ts = _read("lib/types.ts")
    status_type = _block(types_ts, "export interface VoiceStatus {", "\n}\n")
    assert "download_job_id?: string | null;" in status_type and "\n  job_id" not in status_type

    rules = _read("lib/voice.ts")
    for name in (
        "voicePlan", "pickRecorderMime", "canUseMicrophone", "transcriptInsertion",
        "stripMarkdownForSpeech", "transcriptStatusLine",
    ):
        assert f"export function {name}(" in rules, name
    assert "export const VOICE_INSECURE_HINT = 'voice needs https or localhost';" in rules
    assert "export const VOICE_LISTENING_TIP = 'Listening…';" in rules
    plan = _block(rules, "export function voicePlan(", "\n}\n")
    assert "'insecure'" in plan and "'download-needed'" in plan
    assert "canUseMicrophone(" in plan, "one mic gate: the helper the Node test covers drives the plan"


def test_read_aloud_toggle_is_browser_only_and_settings_clears_its_key() -> None:
    toggle = _read("components/ReadAloudToggle.tsx")
    assert "window.speechSynthesis.speak(" in toggle
    assert "window.speechSynthesis.cancel()" in toggle
    assert "aria-pressed={enabled}" in toggle
    assert "stripMarkdownForSpeech(" in toggle
    assert "VOICE_READ_ALOUD_KEY" in toggle
    assert "'@/lib/api'" not in toggle, "Read aloud is the browser's own synthesis; no server call"

    rules = _read("lib/voice.ts")
    assert "export const VOICE_READ_ALOUD_KEY = 'nvh.voice.readAloud';" in rules
    settings = _read("app/settings/page.tsx")
    keys = _block(settings, "const BROWSER_KEYS = [", "\n];")
    assert "'nvh.voice.readAloud'" in keys, "Clear browser data must drop the Read-aloud preference"


# ───────────────────────────────────────────────────────────────────────────
# D2: the /integrations snippet carries the nvh launch one-liner
# ───────────────────────────────────────────────────────────────────────────


def test_integrations_snippet_carries_the_launch_one_liner() -> None:
    page = _read("app/integrations/page.tsx")
    assert "nvh launch <tool> --print" in page


# ───────────────────────────────────────────────────────────────────────────
# The docs describe the Wave D surfaces
# ───────────────────────────────────────────────────────────────────────────


def test_webui_doc_names_the_mic_read_aloud_and_nvh_launch() -> None:
    webui = _doc("WEBUI.md")
    assert "hold-to-talk" in webui
    assert "never sent" in webui
    assert "Read aloud" in webui
    assert "voice needs https or localhost" in webui
    assert "Download model" in webui
    assert "`nvh launch <tool> --print`" in webui
    assert "components/VoiceButton.tsx" in webui and "components/ReadAloudToggle.tsx" in webui
    developing = webui[webui.index("## Developing the UI") :]
    assert "`voice`" in developing, "the node test list names voice.test.mjs's helper"


def test_mascot_doc_has_the_recording_row() -> None:
    mascot = _doc("MASCOT.md")
    row = next(line for line in mascot.splitlines() if "hold-to-talk" in line)
    assert "Listening…" in row
    assert "`sayMascotTip`" in row and "`dismissMascotTip`" in row
    assert "`thinking`" in row, "the row must say why the sprite does not move"


def test_testing_and_architecture_docs_list_the_wave_d_guards() -> None:
    testing = _doc("TESTING.md")
    assert "`test_launch.py`" in testing
    assert "`test_voice.py`" in testing
    web_bullet = testing[testing.index("- **Web**") :]
    assert "`voice`" in web_bullet
    assert "nvh/api/routes/" in _doc("ARCHITECTURE.md")


def test_configuration_and_models_docs_name_the_voice_extra() -> None:
    config = _doc("CONFIGURATION.md")
    assert "| `NVH_VOICE_STT_MODEL` | `small.en` |" in config
    assert "### Voice from the Wizard chat" in config
    assert "`nvh.voice.readAloud`" in config
    assert "never fetched implicitly" in config
    models = _doc("MODELS.md")
    assert "`nvhive[voice]`" in models
    assert "no local TTS pack" in models


def test_chat_home_follows_new_wizard_thread_and_has_narrow_mode_switch() -> None:
    page = _read("app/page.tsx")
    handler = _block(page, "const onConversationsChanged = () => {", "window.addEventListener(")
    assert "refreshConversations()" in handler
    assert "get('c')" in handler and "setActiveConvId(id)" in handler
    assert "CONVERSATIONS_CHANGED_EVENT, onConversationsChanged" in page
    assert page.count("MODE_TABS.map(") >= 2
    assert page.count('aria-label="Chat mode"') == 2
    assert "sm:hidden rounded-md" in page


# ───────────────────────────────────────────────────────────────────────────
# The guided first run (0.47 S3): three lines in the empty state, one action
# on each banner
# ───────────────────────────────────────────────────────────────────────────


def test_empty_state_reads_starters_from_the_profiles_not_a_typed_list() -> None:
    empty = _read("components/chat/EmptyState.tsx")
    assert "p.starter" in empty, "starters come from the agent profiles' `starter` field"
    assert "AGENT_STARTERS" not in empty
    for typed in (
        "Why isn't Ollama responding?",
        "Help me pick a mission for image gen.",
        "Refresh the local model list.",
        "Review the diff in my current branch",
    ):
        assert typed not in empty, f"hand-typed starter {typed!r} must live nowhere in EmptyState"
    # The only fallback list is the pure helper's.
    assert "Summarise a file" in _read("lib/firstRun.ts")
    assert "Summarise a file" not in empty


def test_empty_state_renders_the_three_first_run_lines() -> None:
    empty = _read("components/chat/EmptyState.tsx")
    assert "import { FALLBACK_STARTERS, firstRunLines } from '@/lib/firstRun'" in empty
    assert "firstRunLines({" in empty
    assert "lines.model" in empty and "lines.later" in empty
    assert 'href="/setup"' in empty
    for call in ("getInstalledModels()", "getInstallJobs(", "getWizardContext()"):
        assert call in empty, call
    assert "nvh.firstRun.tip" in empty
    assert "Ask me what this machine can do" in empty
    assert "sayMascotTip(" in empty


def test_first_run_docs_name_the_lines_and_the_tip() -> None:
    assert "nvh.firstRun.tip" in _doc("MASCOT.md")
    webui = _doc("WEBUI.md")
    assert "web/lib/firstRun.ts" in webui and "`firstRun`" in webui
    assert "`firstRun`" in _doc("TESTING.md")


def test_banners_end_with_one_action() -> None:
    banner = _read("components/ApiHealthBanner.tsx")
    assert "Start the API" in banner
    assert "/api/services/start-api" in banner, "same bridge route SystemConsole posts to"
    assert "/api/services/start-api" in _read("components/SystemConsole.tsx")
    welcome = _read("components/WelcomeBackPanel.tsx")
    assert "Open the console" in welcome


# One header and states that name the next step (0.47 S4).
_PAGE_HEADER_PAGES = (
    "agents", "analytics", "integrations", "models", "providers",
    "schedules", "settings", "system", "vault", "setup",
)


def test_every_page_under_the_shell_uses_the_shared_page_header() -> None:
    for page in _PAGE_HEADER_PAGES:
        source = _read(f"app/{page}/page.tsx")
        assert "import PageHeader from '@/components/PageHeader'" in source.replace('"', "'"), page
        assert "<PageHeader" in source, page


def test_empty_and_error_states_name_the_next_step() -> None:
    pins = {
        "vault": "Save a note from the chat with /save, or add one above.",
        "schedules": "Create one below — ask or convene, every 30m, 1h or 1d.",
        "agents": "Press + Create your first agent to add one.",
        "models": "Start the API from the console at the top, then reload.",
    }
    for page, sentence in pins.items():
        assert sentence in _read(f"app/{page}/page.tsx"), page


def test_auto_restart_message_clears_and_needs_two_failures() -> None:
    console = _read("components/SystemConsole.tsx")
    assert (
        "m.startsWith(AUTO_RESTART_MESSAGE_PREFIX) ? null : m" in console
    ), "first healthy probe clears the auto-restart message"
    assert "apiHealthy === true && actionMessage?.startsWith(AUTO_RESTART_MESSAGE_PREFIX)" in console
    assert "AUTO_RESTART_CONFIRM_GAP_MS = 5_000" in console
    assert "!(await probeApiOnce())" in console, "a second failed probe must confirm before restart"


# ───────────────────────────────────────────────────────────────────────────
# The chat home: Stop in the Wizard, an idle timeout in Ask and Convene,
# one-shot deep links, and installed models in Ask's picker
# ───────────────────────────────────────────────────────────────────────────

WEB_CHAT_HELPERS = ("chatStream", "modelChoice", "wizardDeepLink")


@pytest.mark.parametrize("helper", WEB_CHAT_HELPERS)
def test_web_chat_helper_is_pure_and_has_a_node_test(helper: str) -> None:
    source = _read(f"lib/{helper}.ts")
    test_file = WEB / "lib" / f"{helper}.test.mjs"
    assert test_file.is_file(), test_file
    assert f"from './{helper}.ts'" in test_file.read_text(encoding="utf-8")
    assert "'use client'" not in source
    assert "from 'react'" not in source and "from 'next" not in source
    assert "from '@/" not in source, "the @/ alias is a Next resolution; Node has none"
    assert not RUNTIME_IMPORT.search(source)


def test_wizard_thread_has_a_stop_control_and_an_abort_is_never_an_error() -> None:
    thread = _read("components/chat/WizardThread.tsx")
    # While a turn streams the Send button is Stop; the dead "Asking..." label is gone.
    assert "onClick={stopAnswer}" in thread and "Asking..." not in thread
    stop = _block(thread, "const stopAnswer = useCallback(() => {", "\n  }, []);\n")
    assert "stoppedRef.current = controller;" in stop and "controller.abort();" in stop
    # Esc does the same, but not while a dialog is open.
    assert "event.key !== 'Escape'" in thread
    assert "if (modal !== 'none' || creatingAgent) return;" in thread
    # The composer keeps the focus (and the keys) while a turn streams.
    composer = _block(thread, "<textarea", "/>")
    assert "disabled=" not in composer
    # Leaving the thread ends the stream.
    assert "useEffect(() => () => {\n    abortRef.current?.abort();\n  }, []);" in thread

    send = thread[thread.index("const send = async (opts: SendOptions = {}) =>") :]
    catch = _block(send, "} catch (err) {", "} finally {")
    aborted, failed = catch.split("} else {")
    assert "isStreamAbort(err, controller.signal)" in aborted, "the signal is asked, not only the error's name"
    assert "stoppedRef.current === controller" in aborted and "withStoppedTurn(" in aborted
    assert "role: 'system' as const" in aborted, "the stopped line is a muted system row, not a new Message field"
    assert "setError(" not in aborted and "publishMascot({ type: 'error' })" not in aborted
    assert "setError(" in failed

    rules = _read("lib/chatStream.ts")
    assert "export const WIZARD_STOPPED_NOTE = 'Stopped." in rules
    assert "export function withStoppedTurn<" in rules and "export function isStreamAbort(" in rules


def test_ask_and_convene_stop_on_silence_not_on_a_clock() -> None:
    page = _read("app/page.tsx")
    assert "60000" not in page, "the cut-off 60 s after an answer began is gone"
    assert "const wait = idleWaitMs(last, Date.now());" in page
    assert "timer = setTimeout(look, STREAM_IDLE_TIMEOUT_MS);" in page
    idle = _block(page, "const handleIdleStop = useCallback(() => {", "}, [teardownStreams]);")
    assert "teardownStreams();" in idle
    assert "content: STREAM_IDLE_NOTE" in idle and "withIdleStop(prev, note)" in idle

    # Every token and every council event restarts the clock.
    submit = page[page.index("const handleSubmit = useCallback(async (") :]
    assert re.search(r"\(chunk\) => \{\n\s+alive\(\);", submit), "a token restarts the clock"
    for callback in (
        "onStart", "onMemberStart", "onMemberChunk", "onMemberComplete",
        "onMemberFailed", "onSynthesisStart", "onSynthesisChunk", "onSynthesisComplete",
    ):
        assert re.search(rf"{callback}: \([^)]*\) => \{{\n\s+alive\(\);", submit), callback
    # Poll and a question with an image are one request each: nothing to watch.
    assert page.count("streamActivityRef.current = null;") == 2

    rules = _read("lib/chatStream.ts")
    # 200 s: longer than the API's own 180 s stall limit for a local model, so the
    # server's precise error wins over the page's generic note.
    assert "export const STREAM_IDLE_TIMEOUT_MS = 200_000;" in rules
    assert "nothing arrived for more than three minutes" in rules


def test_wizard_deep_links_are_acted_on_once_and_leave_the_url() -> None:
    thread = _read("components/chat/WizardThread.tsx")
    consume = _block(thread, "function consumeDeepLinkParams(", "\n}\n")
    assert "withoutDeepLinkParams(window.location.href, names)" in consume
    assert "window.history.replaceState(null, '', next)" in consume
    # The starter leaves the URL before the turn starts, so `send` stamps `?c=`
    # onto a URL that no longer carries it.
    fired = thread[thread.index("issueHandledRef.current = true;") :]
    assert fired.index("consumeDeepLinkParams(WIZARD_STARTER_PARAMS);") < fired.index(
        "void sendRef.current?.({ text: starter });"
    )
    assert "consumeDeepLinkParams(WIZARD_PROFILE_PARAMS)" in thread

    rules = _read("lib/wizardDeepLink.ts")
    assert "WIZARD_STARTER_PARAMS: readonly string[] = ['starter', 'issue'];" in rules
    assert "WIZARD_PROFILE_PARAMS: readonly string[] = ['profile'];" in rules


def test_ask_lists_installed_models_and_the_hero_counts_the_same_list() -> None:
    page = _read("app/page.tsx")
    assert "Promise.allSettled([getModels(), getStudioModels(), getInstalledModels()])" in page
    assert "setModels(mergeModelOptions({" in page
    assert "const selectedModel = selectedModelId(pickedModel, models, providerHealth);" in page
    assert "setSelectedModel" not in page, "the default is derived; only the person's pick is state"
    assert "const localModelCount = installedLocalCount(models);" in page
    assert page.count("...modelRequest(models, turnModel)") == 2, (
        "the stream and the image request both name the turn's model and, for a local one, its provider"
    )
    assert "model: selectedModel || undefined" not in page
    assert "interface ModelOption" not in page, "the option shape lives in lib/modelChoice.ts"

    # The Wizard's first-run line and Ask's picker skip embedding models by one rule.
    empty = _read("components/chat/EmptyState.tsx")
    assert "import { installedChatModels } from '@/lib/modelChoice';" in empty
    assert "installedChatModels(models)[0]?.name ?? null" in empty
    assert "/embed/i" not in empty

    rules = _read("lib/modelChoice.ts")
    for name in (
        "mergeModelOptions", "defaultModelId", "selectedModelId", "modelRequest",
        "installedLocalCount", "installedChatModels", "isEmbeddingModel",
    ):
        assert f"export function {name}" in rules, name


# ───────────────────────────────────────────────────────────────────────────
# The Wizard thread after the 0.47.1 review: code blocks readable in both
# themes, ordered lists keep their numbers, and Esc, Stop, the sidebar and
# the mascot when a streaming turn ends some other way than `done`
# ───────────────────────────────────────────────────────────────────────────


def _luminance(colour: str) -> float:
    """WCAG relative luminance of a ``#rrggbb`` colour."""
    channels = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    red, green, blue = (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def test_code_block_sets_its_own_text_colour_on_its_dark_surface() -> None:
    message = _read("components/ChatMessage.tsx")
    block = _block(message, "function CodeBlock(", "\n}\n")
    pre = re.search(r'<pre className="([^"]*)"', block)
    assert pre, "the code content is a <pre> with a literal className"
    classes = pre.group(1).split()
    surfaces = [c for c in classes if re.fullmatch(r"bg-\[#[0-9a-fA-F]{6}\]", c)]
    inks = [c for c in classes if re.fullmatch(r"text-\[#[0-9a-fA-F]{6}\]", c)]
    assert len(surfaces) == 1, classes
    # Without a colour of its own the plain tokens (most of a shell command)
    # take the bubble's, which in the light theme is near-black on near-black.
    assert len(inks) == 1, "the <pre> names its text colour; it must not inherit the bubble's"
    assert not any(c.startswith("dark:") for c in classes), "one dark surface in both themes, so one colour"
    lighter, darker = sorted(
        (_luminance(surfaces[0][len("bg-[") : -1]), _luminance(inks[0][len("text-[") : -1])), reverse=True
    )
    assert (lighter + 0.05) / (darker + 0.05) >= 7, "the code text clears WCAG AAA on its surface"


def test_markdown_renderer_reads_its_line_rules_from_the_pure_helper() -> None:
    message = _read("components/ChatMessage.tsx")
    assert "import { markdownBlocks } from '@/lib/markdownBlocks';" in message
    renderer = message[message.index("export function MarkdownContent(") : message.index("// ─── Conversation Export")]
    assert "const blocks = markdownBlocks(content);" in renderer
    # An ordered item shows the number its line was written with: counting the
    # items of the run read 1. / 1. / 1. across blank lines and code blocks.
    assert "orderedItems.push({ number: block.number, text: parseInline(block.text) });" in renderer
    assert "{item.number}." in renderer and "{idx + 1}." not in renderer
    # Where a fenced block starts and ends (an indented one too) is the helper's rule alone.
    assert "startsWith('```')" not in message

    rules = _read("lib/markdownBlocks.ts")
    test_file = WEB / "lib" / "markdownBlocks.test.mjs"
    assert test_file.is_file(), test_file
    assert "from './markdownBlocks.ts'" in test_file.read_text(encoding="utf-8")
    assert "'use client'" not in rules
    assert "from 'react'" not in rules and "from 'next" not in rules and "from '@/" not in rules
    assert not RUNTIME_IMPORT.search(rules)
    assert "export function markdownBlocks(content: string): MarkdownBlock[] {" in rules
    assert "{ kind: 'ordered'; number: string; text: string }" in rules


def test_esc_stops_the_answer_only_when_nothing_else_on_the_page_wants_it() -> None:
    thread = _read("components/chat/WizardThread.tsx")
    listener = _block(thread, "const onKeyDown = (event: KeyboardEvent) => {", "\n    };\n")
    shell = "if (modal !== 'none' || creatingAgent) return;"
    page = "if (escBelongsElsewhere(event.target, composerRef.current, document)) return;"
    assert shell in listener and page in listener
    assert listener.index(shell) < listener.index(page) < listener.index("stopAnswer();")

    rules = _read("lib/chatStream.ts")
    assert "export function escBelongsElsewhere(" in rules
    assert "export const ESC_FIELD_SELECTOR = 'input, textarea, select';" in rules
    assert "export const OPEN_DIALOG_SELECTOR = '[role=\"dialog\"][aria-modal=\"true\"]';" in rules
    # The debug report closes on Esc from a window listener and tells nobody:
    # the rule finds it by these two attributes, so the dialog must keep them.
    report = _read("components/DebugReportButton.tsx")
    assert 'role="dialog"' in report and 'aria-modal="true"' in report


def test_a_turn_that_ends_without_done_still_settles_the_mascot_and_the_sidebar() -> None:
    thread = _read("components/chat/WizardThread.tsx")
    send = thread[thread.index("const send = async (opts: SendOptions = {}) =>") :]

    # The offline helper's answer and a specialist's refusal arrive as `error`,
    # after the server stored the turn: the sidebar row is refreshed as on `done`.
    error_case = _block(send, "case 'error': {", "\n          }\n")
    assert "if (convId) announceConversationsChanged();" in error_case

    catch = _block(send, "} catch (err) {", "} finally {")
    aborted, _failed = catch.split("} else {")
    assert "const stopped = stoppedRef.current === controller;" in aborted
    stop_only = _block(aborted, "if (stopped) {", "\n        }\n")
    every_abort = aborted[aborted.index(stop_only) + len(stop_only) :]
    # Outside the Stop branch: an abort nobody pressed Stop for (leaving the
    # thread) settles the mascot too, and the server stores that turn as well.
    settle = "setMascotState(mascotStateAfterAbort(stopped, pendingConfirm.length));"
    refresh = "if (convId) setTimeout(announceConversationsChanged, STOPPED_TURN_REFRESH_DELAY_MS);"
    assert settle in every_abort and "setMascotState(" not in stop_only
    assert refresh in every_abort
    # Never at once: the server writes a stopped turn from a task of its own.
    assert "announceConversationsChanged()" not in aborted

    rules = _read("lib/chatStream.ts")
    assert "export function mascotStateAfterAbort(" in rules
    assert "export const STOPPED_TURN_REFRESH_DELAY_MS = 500;" in rules


def test_stop_is_a_button_of_its_own_and_ignores_the_tail_of_a_double_click() -> None:
    thread = _read("components/chat/WizardThread.tsx")
    stop = _block(thread, '<button\n              key="stop"', "</button>")
    assert "onClick={stopAnswer}" in stop
    # The second click of a double-click on Send lands on Stop: dropped in the
    # capture phase, before `onClick` runs.
    assert "onClickCapture={dropRepeatClick}" in stop
    guard = _block(thread, "function dropRepeatClick(event: React.MouseEvent): void {", "\n}\n")
    assert "if (isRepeatClick(event.detail)) event.stopPropagation();" in guard
    # Its press must not leave the focus on Stop either, where the next Space
    # or Enter would end the answer: the press is refused its default.
    assert "onMouseDown={refuseRepeatPress}" in stop
    press = _block(thread, "function refuseRepeatPress(event: React.MouseEvent): void {", "\n}\n")
    assert "if (isRepeatClick(event.detail)) event.preventDefault();" in press
    # Keyed apart, so React mounts Stop as a new node and the focus a single
    # click left on Send is not carried onto it.
    send_button = _block(thread, '<button\n              key="send"', "</button>")
    assert "onClick={() => void send()}" in send_button
    # The mirror: Send is back under the pointer when a stop settles, so no
    # click carried over from Stop (the second, third, fourth of someone
    # clicking Stop again and again) may send the draft. Its press is refused
    # the focus too: left on Send, the next Space or Enter would send it.
    assert "onClickCapture={dropCarriedClick}" in send_button
    assert "onMouseDown={refuseCarriedPress}" in send_button
    carried_press = _block(thread, "function refuseCarriedPress(event: React.MouseEvent): void {", "\n}\n")
    assert "if (isCarriedClick(event.detail)) event.preventDefault();" in carried_press
    carried = _block(thread, "function dropCarriedClick(event: React.MouseEvent): void {", "\n}\n")
    assert "if (isCarriedClick(event.detail)) event.stopPropagation();" in carried

    rules = _read("lib/chatStream.ts")
    # Only the click that directly follows the other button's: a third and
    # later click of a run must still stop the answer.
    assert "export function isRepeatClick(detail: number): boolean {\n  return detail === 2;\n}" in rules
    assert "export function isCarriedClick(detail: number): boolean {\n  return detail > 1;\n}" in rules
