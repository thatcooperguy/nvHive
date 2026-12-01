"""Regression tests for release, packaging, and rootless deployment hardening."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from packaging.requirements import Requirement

import nvh.core.local_models as lm
from nvh.storage import repository

ROOT = Path(__file__).resolve().parents[1]


_SELF_EXTRA = re.compile(r"^nvhive\[(?P<names>[^\]]+)\]$")

# Ollama names that left the registry or the tier table. No installer may
# carry one as a pull target; comments explaining history are exempt.
RETIRED_TAGS = (
    "nemotron-omni", "nemotron-3-nano-omni", "nemotron:70b", "nemotron-3-super", "nemotron-mini",
    "nemotron", "qwen2.5-coder", "qwen2.5", "minicpm-v", "llava", "bakllava", "llama3.3:70b",
    "llama3.1", "deepseek-r1", "codellama", "gemma2", "phi4", "mistral:7b", "llama3.2:3b",
)
_INLINE_COMMENT = re.compile(r"\s+#\s.*$", re.MULTILINE)


def _shell_code_only(text: str) -> str:
    """Drop full-line and trailing ``# ...`` comments (bash and PowerShell share the syntax)."""
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    return _INLINE_COMMENT.sub("", "\n".join(lines))


def _tag_in_code(tag: str, code: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_.-]){re.escape(tag)}(?![A-Za-z0-9_.-])", code) is not None


def _resolve_extra(extras: dict[str, list[str]], name: str) -> list[str]:
    """Expand ``nvhive[a,b]`` self-references into the concrete requirement list."""
    out: list[str] = []
    for req in extras[name]:
        match = _SELF_EXTRA.match(req)
        if match:
            for inner in match.group("names").split(","):
                out.extend(_resolve_extra(extras, inner.strip()))
        else:
            out.append(req)
    return out


def test_all_extra_contains_runtime_extras() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = data["project"]["optional-dependencies"]
    all_extra = _resolve_extra(extras, "all")

    for group in ("serve", "nvidia", "mcp", "vision", "browser", "rag", "jupyter"):
        assert set(extras[group]).issubset(all_extra)
    # Self-referential extras must not list any package twice.
    assert len(all_extra) == len(set(all_extra))
    assert len(_resolve_extra(extras, "dev")) == len(set(_resolve_extra(extras, "dev")))
    assert "mcp>=1.0,<3" in _resolve_extra(extras, "dev")


def test_voice_extra_carries_the_win_arm64_marker_and_stays_outside_all() -> None:
    """0.46 §8 / O6: `nvhive[voice]` is faster-whisper behind an environment marker
    that skips Windows on Arm (CTranslate2 and PyAV ship no win_arm64 wheels, so the
    extra installs nothing there instead of failing outright), and it stays outside
    `all` and `dev` so a full install never pulls a CPU inference stack. The marker
    is checked by evaluation, not by its spelling: PEP 508 has no prefix `not`, so
    the design's `not (a and b)` is written as `a' or b'`."""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = data["project"]["optional-dependencies"]

    assert len(extras["voice"]) == 1
    req = Requirement(extras["voice"][0])
    assert req.name == "faster-whisper"
    assert any(spec.operator == ">=" for spec in req.specifier)
    assert req.marker is not None
    marker = str(req.marker)
    for token in ("sys_platform", "win32", "platform_machine", "ARM64"):
        assert token in marker
    assert req.marker.evaluate({"sys_platform": "win32", "platform_machine": "ARM64"}) is False
    assert req.marker.evaluate({"sys_platform": "win32", "platform_machine": "AMD64"}) is True
    assert req.marker.evaluate({"sys_platform": "linux", "platform_machine": "aarch64"}) is True
    assert req.marker.evaluate({"sys_platform": "linux", "platform_machine": "x86_64"}) is True
    assert req.marker.evaluate({"sys_platform": "darwin", "platform_machine": "arm64"}) is True

    for umbrella in ("all", "dev"):
        groups = {
            name.strip()
            for req_text in extras[umbrella]
            if (match := _SELF_EXTRA.match(req_text))
            for name in match.group("names").split(",")
        }
        assert "voice" not in groups
        assert not any(r.startswith("faster-whisper") for r in _resolve_extra(extras, umbrella))


# What each one-line installer hands pip. README promises that a PDF dropped
# in the chat is ingested (the `rag` extra's pypdf) and that an MCP server and
# client ship (the `mcp` extra's SDK), so both ride along with the API
# (`serve`). `nvidia` is the NVML binding: a Mac has no NVIDIA driver for it
# to query, so the macOS installer leaves it out.
INSTALLER_EXTRAS = {
    "install.sh": "serve,nvidia,rag,mcp",
    "install.ps1": "serve,nvidia,rag,mcp",
    "install-mac.sh": "serve,rag,mcp",
}
_EDITABLE_INSTALL = re.compile(r'install\s+(?:-q\s+)?-e\s+"\$NVH_REPO(?P<extras>\[[^\]"]*\])?"')


@pytest.mark.parametrize("name", sorted(INSTALLER_EXTRAS))
def test_installers_install_the_rag_and_mcp_extras(name: str) -> None:
    """Every editable install an installer runs (fresh, update, venv heal, the
    Windows on Arm retry) names the same extras, and they include `rag` and
    `mcp`. Before this pin the Linux and Windows installers stopped at
    `[serve,nvidia]` and the macOS one installed the bare package, so on a
    machine set up exactly as README says a dropped PDF was skipped with
    "pip install nvhive[rag]" and `nvh mcp` answered "MCP SDK not installed".
    `voice` stays out: it is large and outside `all` by design."""
    code = _shell_code_only((ROOT / name).read_text(encoding="utf-8"))
    found = [match.group("extras") or "" for match in _EDITABLE_INSTALL.finditer(code)]
    assert len(found) >= 3, f"{name}: expected the fresh, update and heal installs, found {found}"
    assert set(found) == {f"[{INSTALLER_EXTRAS[name]}]"}

    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = data["project"]["optional-dependencies"]
    wanted = INSTALLER_EXTRAS[name].split(",")
    assert {"serve", "rag", "mcp"} <= set(wanted)
    assert "voice" not in wanted
    assert set(wanted) <= set(extras)
    # The two promises, by the package that keeps each.
    assert [Requirement(req).name for req in extras["rag"]] == ["pypdf"]
    assert [Requirement(req).name for req in extras["mcp"]] == ["mcp"]
    # Every extra an installer names is also in `dev`, which CI installs before
    # the suite runs, so the set is resolved together on every push.
    dev = set(_resolve_extra(extras, "dev"))
    for extra in wanted:
        assert set(_resolve_extra(extras, extra)) <= dev


def test_runtime_dependencies_match_imports() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    names = {re.split(r"[\[<>=!;\s]", dep, maxsplit=1)[0] for dep in data["project"]["dependencies"]}

    assert "packaging" in names  # nvh/integrations/wizard/setup_agent.py
    assert "pydantic-settings" not in names  # nothing imports it
    assert "strict" not in data["tool"]["mypy"]  # CI gates two packages, not the tree


def test_release_workflow_has_tag_version_parity_gate() -> None:
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")

    assert "Verify release version matches tag" in workflow
    assert "RELEASE_TAG" in workflow
    assert "pyproject.toml" in workflow
    assert "nvh/__init__.py" in workflow


def _workflow(name: str) -> dict:
    return yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"))


def _triggers(workflow: dict) -> dict:
    # PyYAML reads a bare `on:` key as the boolean True.
    return workflow.get(True, workflow.get("on"))


def test_ci_workflow_is_dispatchable_and_exercises_both_mcp_sdk_majors() -> None:
    """0.44.1: a red matrix can be re-run from the Actions tab, the test step
    prints the slowest tests, and the `mcp-v1` job keeps the mcp 1.x branch of
    the dual-SDK shim green now that the dev extra resolves the 2.x SDK."""
    ci = _workflow("ci.yml")
    assert "workflow_dispatch" in _triggers(ci)
    test_steps = {s.get("name"): s.get("run", "") for s in ci["jobs"]["test"]["steps"]}
    assert "--durations=25" in test_steps["Test"]
    v1 = " ".join(s.get("run", "") for s in ci["jobs"]["mcp-v1"]["steps"])
    assert '"mcp<2"' in v1
    for name in ("test_mcp_server.py", "test_mcp_client.py", "test_mcp_cabinet_sync.py", "test_cli_mcp_group.py"):
        assert f"tests/{name}" in v1


def test_ci_security_job_audits_the_project_dependency_set() -> None:
    """SECURITY.md says the `security` job runs pip-audit over nvHive's resolved
    dependency set. A bare `pip-audit` audits only the current interpreter, so
    the project must be installed before the audit step, and the editable
    checkout (no PyPI entry) must be skipped with `--skip-editable`; `--strict`
    is not used because it makes that skip fatal (0.46)."""
    steps = _workflow("ci.yml")["jobs"]["security"]["steps"]
    runs = [s.get("run", "") for s in steps]
    install = next(i for i, run in enumerate(runs) if 'pip install -e ".[dev]"' in run)
    # 0.46 §8 widened the audit to the voice extra's tree (ctranslate2, huggingface_hub,
    # tokenizers) in its own non-blocking step: native wheels can lag a Python release and
    # must never turn the audit red or skip it.
    voice = next(i for i, run in enumerate(runs) if 'pip install -e ".[voice]"' in run)
    assert steps[voice].get("continue-on-error") is True
    assert steps[install].get("continue-on-error") is None, "the dev install is the hard one"
    audit = next(i for i, run in enumerate(runs) if run.startswith("pip-audit"))
    assert install < voice < audit
    assert "--skip-editable" in runs[audit]
    assert "--strict" not in runs[audit], "--strict makes the skipped editable checkout fatal"


def test_ci_build_job_smokes_the_wheel_with_nvh_launch_list() -> None:
    """0.46 §5: `nvh launch --list` loads the bundled nvh/data/launch_targets.json from the
    installed wheel, so a package-data regression fails the build. Nothing in pytest reads the
    built wheel (tests/test_single_root.py checks the source tree against the globs), so this
    step is the guard and this pin keeps it."""
    steps = _workflow("ci.yml")["jobs"]["build"]["steps"]
    verify = next(s for s in steps if s.get("name") == "Install wheel in clean venv")["run"]
    lines = [line.strip() for line in verify.splitlines() if line.strip()]
    install = next(i for i, line in enumerate(lines) if "pip install dist/*.whl" in line)
    for command in ("nvh version", "nvh --help", "nvh launch --list"):
        hit = next(i for i, line in enumerate(lines) if command in line)
        assert install < hit, command


def test_ci_voice_extra_step_is_informational_on_the_arm_runner() -> None:
    """0.46 §8 / O6: the `test` job carries one non-blocking step that installs the
    `voice` extra and imports faster_whisper on the ubuntu-24.04-arm matrix entry
    only, between the dev install and Lint, so the arm64 wheel story is observed on
    every push without ever turning the matrix red."""
    ci = _workflow("ci.yml")
    job = ci["jobs"]["test"]
    assert any(entry.get("os") == "ubuntu-24.04-arm" for entry in job["strategy"]["matrix"]["include"])
    names = [s.get("name") for s in job["steps"]]
    assert names.count("Voice extra (informational, arm64)") == 1
    assert names.index("Install dependencies") < names.index("Voice extra (informational, arm64)") < names.index("Lint")
    step = next(s for s in job["steps"] if s.get("name") == "Voice extra (informational, arm64)")
    assert step.get("continue-on-error") is True
    assert "matrix.os == 'ubuntu-24.04-arm'" in step.get("if", "")
    assert 'pip install -e ".[voice]"' in step["run"]
    assert "import faster_whisper" in step["run"]
    # The dev install itself is unchanged: the matrix never installs the extra for real.
    install = next(s for s in job["steps"] if s.get("name") == "Install dependencies")
    assert install["run"] == 'pip install -e ".[dev]"'


def test_installer_workflow_runs_on_main_pushes_with_the_pr_path_filter() -> None:
    """0.44.1: the installer contracts run when a change to an installer or its
    harness lands on main, with the same path filter the PR trigger uses, so a
    green PR is never the last time they ran."""
    on = _triggers(_workflow("installer.yml"))
    assert on["push"]["branches"] == ["main"]
    assert on["push"]["paths"] == on["pull_request"]["paths"]
    assert "workflow_dispatch" in on


# Marks pytest itself (or a required plugin) provides; everything else used in
# tests/ must be declared in pyproject's `markers`.
_PYTEST_BUILTIN_MARKS = frozenset({
    "asyncio", "filterwarnings", "parametrize", "skip", "skipif", "timeout", "usefixtures", "xfail",
})


def test_every_custom_pytest_marker_is_registered() -> None:
    """`network` (opt-in live probes) and `slow` (subprocess-heavy suites, the
    `-m "not slow"` quick run) are registered in pyproject.toml, and no test
    uses a mark that is not: an unregistered mark prints
    PytestUnknownMarkWarning on every run and fails `--strict-markers`."""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    registered = {m.split(":", 1)[0].strip() for m in data["tool"]["pytest"]["ini_options"]["markers"]}
    assert {"network", "slow"} <= registered

    used: set[str] = set()
    for path in (ROOT / "tests").glob("*.py"):
        used.update(re.findall(r"pytest\.mark\.([A-Za-z_]\w*)", path.read_text(encoding="utf-8")))
    unregistered = used - _PYTEST_BUILTIN_MARKS - registered
    assert not unregistered, f"marks used in tests/ but not registered in pyproject.toml: {sorted(unregistered)}"


def test_repository_default_db_path_prefers_rootless_state(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("HIVE_DATA_DIR", raising=False)
    monkeypatch.delenv("NVH_STATE", raising=False)
    monkeypatch.setenv("NVH_HOME", str(tmp_path / "nvhive"))

    assert repository._default_db_path() == tmp_path / "nvhive" / "state" / "nvhive.db"

    monkeypatch.setenv("NVH_STATE", str(tmp_path / "state"))
    assert repository._default_db_path() == tmp_path / "state" / "nvhive.db"

    # 0.44: the pre-0.44 HIVE_DATA_DIR knob is no longer read (the legacy
    # migration warns when it is still exported); NVH_STATE is the relocation.
    monkeypatch.setenv("HIVE_DATA_DIR", str(tmp_path / "data"))
    assert repository._default_db_path() == tmp_path / "state" / "nvhive.db"


def test_linux_installer_handles_missing_ensurepip_without_root() -> None:
    install = (ROOT / "install.sh").read_text(encoding="utf-8")

    assert "create_rootless_venv" in install
    assert "--without-pip" in install
    assert "bootstrap.pypa.io/get-pip.py" in install
    assert "create_managed_python_env" in install
    assert "$HOME/miniforge3/bin/python" in install
    assert "apt install" not in install


def test_linux_installer_autodetects_persistent_home_and_installs_reset_helper() -> None:
    install = (ROOT / "install.sh").read_text(encoding="utf-8")

    assert "home_is_persistent_candidate" in install
    assert 'roots+=("$HOME"' in install
    assert 'home="$base/nvhive"' in install
    assert "install_uninstall_script" in install
    assert "install_command_shims" in install
    assert "~/.local/bin/nvh" in install
    assert "$NVH_HOME/uninstall.sh" in install
    assert "nvh-uninstall" in install
    assert "# >>> nvhive rootless env >>>" in install


def test_linux_installer_aligns_gpu_model_config_and_auto_launch() -> None:
    install = (ROOT / "install.sh").read_text(encoding="utf-8")

    # 0.43: the installer carries no model ladder of its own. After
    # `pip install` it sources `nvh models tiers --shell` — the
    # nvh.core.local_models table rendered as NVH_TIER_<n>_* assignments —
    # and walks the variables: the tier's CHAT pick becomes
    # DEFAULT_OLLAMA_MODEL and the pull loop's fallback chain is the lower
    # tiers' chat picks down to the CPU fallback. Every tag and boundary
    # therefore comes from one Python table (ROADMAP: derive, don't type).
    assert "models tiers --shell" in install
    assert "load_local_model_tiers" in install
    assert "resolve_default_ollama_model" in install
    assert 'nvh_tier_var "$NVH_TIER_INDEX" CHAT' in install
    assert "NVH_TIER_COUNT" in install
    # GB10 / DGX Spark: nvidia-smi prints "[N/A]" for memory.total, so the
    # pool is MemTotal and the table's own OS reserve comes off it.
    assert "/proc/meminfo" in install
    assert "NVH_UNIFIED_OS_RESERVE_GB" in install
    assert "tr -cd '0-9'" in install
    # The snippet is rendered before config.yaml exists: the call promises no
    # keyboard, so nvh's first-run gate can never write its prompts into it
    # (nvh/cli/main.py exempts `models tiers` by argv as well).
    assert 'NVH_NONINTERACTIVE=1 "$py" -m nvh.cli.main models tiers --shell' in install
    # The budget maths come from the snippet too: the tier snap and the
    # unified OS-reserve curve (min / max / fraction) that tier_table_shell
    # exports. The 512 is only the fallback for a snippet from an older nvh.
    snippet = lm.tier_table_shell()
    for var in (
        "NVH_TIER_SNAP_MB", "NVH_UNIFIED_OS_RESERVE_MIN_GB",
        "NVH_UNIFIED_OS_RESERVE_MAX_GB", "NVH_UNIFIED_OS_RESERVE_FRACTION",
    ):
        assert f"{var}=" in snippet, var
        assert f"${{{var}" in install, var
    assert 'snap_mb="${NVH_TIER_SNAP_MB:-512}"' in install
    assert "nvh_unified_os_reserve_gb" in install
    assert re.search(r"^\s*budget_gb=\$\(\( \(\$\{NVH_GPU_POOL_MB:-0\} \+ 512\)", install, re.M) is None
    # Soft-fallback chain in pull_nvwizard_model_cli — walks the sourced
    # tiers downward instead of failing the install on a 404.
    assert "_nvwizard_fallback_chain" in install
    assert 'nvh_tier_var "$n" CHAT' in install
    assert "CPU_FALLBACK" in install
    # The user opt-out env knob and the skip countdown survive the rewrite.
    assert "NVH_INSTALL_MODEL_DOWNLOAD" in install
    # The HuggingFace GGUF bootstrap for the never-published Omni tags is gone.
    assert "bootstrap_omni_via_hf" not in install
    assert "_nvwizard_hf_gguf_source" not in install
    assert "ggml-org" not in install
    assert "huggingface.co" not in install
    # No literal Ollama tag — current or retired — survives outside comments.
    code = _shell_code_only(install)
    for tag in (*lm.all_tags(), *RETIRED_TAGS):
        assert not _tag_in_code(tag, code), f"install.sh hard-codes {tag!r}"
    assert 'DEFAULT_OLLAMA_MODEL=""' in install
    assert re.search(r'DEFAULT_OLLAMA_MODEL="[A-Za-z]', code) is None
    # The model pull is skipped, never guessed, when the table cannot be read.
    assert '[ -n "$DEFAULT_OLLAMA_MODEL" ] && curl -sf http://localhost:11434/api/tags' in install
    # Original config/auto-launch contract — preserved from before the
    # multimodal refactor so refactoring this code path requires an
    # intentional update.
    assert "sync_ollama_default_model_config" in install
    # 0.45 (Wave 4b): the installer carries no config YAML of its own. The
    # venv Python renders nvh.config.settings.generate_default_config() (the
    # advisor stanzas from the provider spec table, the Ollama default from
    # the tier table) into config.yaml, the file `nvh config init` writes,
    # and set_config_ollama_model then rewrites the whole `default_model:
    # ollama/...` line with the shell's tier pick and, because every Linux
    # install sets Ollama up, switches the Ollama stanza on (third argument
    # `1`, independent of the tier pick). A failed render is not fatal and
    # names `nvh config init` as the way to create the file plus the log that
    # holds the reason; the banner claims nothing about which providers start
    # enabled (that is the spec table's call). The rewrite itself is exercised
    # by test_installer_ollama_rewrite_touches_only_the_ollama_stanza.
    assert "write_default_config" in install
    assert (
        '-c "from nvh.config.settings import generate_default_config; '
        'import sys; sys.stdout.write(generate_default_config())"'
    ) in install
    assert "nvh config init" in install
    assert "'nvh config init'. Log: $NVH_LOGS/pip-install.log" in install
    assert "CFGEOF" not in install
    assert "__NVH_DEFAULT_OLLAMA_MODEL__" not in install
    assert re.search(r"^\s*default_model:", install, re.M) is None
    assert 'if set_config_ollama_model "$HIVE_DIR/config.yaml" "$DEFAULT_OLLAMA_MODEL" 1; then' in install
    assert '"    type: ollama\\n    enabled: false"' in install
    assert 'echo -e "${B}Creating auto-config...${N}"' in install
    assert "enabled by default" not in install
    assert 'MODEL="$DEFAULT_OLLAMA_MODEL"' in install
    assert "launch_webui_after_install" in install
    assert "NVH_INSTALL_LAUNCH" in install
    # As of 2026-05-22 the install launches the service pipeline via
    # `nvh services start --open` (verified-bring-up with Rich Live
    # table), not the old `nvh workstation --launch -y`. The new
    # contract is enforced by test_install_sh_uses_services_start_for_verified_bringup.
    assert "services start --open" in install
    assert "Pulling $MODEL in background" not in install
    # The 2026-05-22 polish PR rewrote "press s to skip" → "[s] to skip"
    # (kbd-style brackets). The contract is "the countdown surfaces a
    # single-key skip option" — match the new form.
    assert "[s] to skip" in install
    # The "WebUI will show…" deferral was removed in PR #82 when model
    # pull became unconditional. The string still appears in a historical-
    # narrative comment explaining the removal, so match the actual bash
    # construct (echo statement) rather than the substring.
    # See test_install_sh_installs_ollama_and_pulls_model_unconditionally.
    assert 'echo -e "${B}WebUI will show AI Wizard model download' not in install


_TIER_MATH_FUNCTIONS = ("nvh_tier_var", "nvh_unified_os_reserve_gb", "resolve_local_model_tier")


def _install_sh_functions(install: str, names: tuple[str, ...]) -> str:
    """The named top-level ``name() { ... }`` blocks of install.sh, verbatim."""
    blocks = []
    for name in names:
        match = re.search(rf"^{re.escape(name)}\(\) \{{\n.*?^\}}\n", install, re.M | re.S)
        assert match, f"install.sh no longer defines {name}()"
        blocks.append(match.group(0))
    return "\n".join(blocks)


_TIER_MATH_CASES = [
    # (pool MiB, unified) -- what nvidia-smi / MemTotal hand install.sh.
    (8192, False),          # 8 GB card, exact
    (24564, False),         # RTX 4090: 23.99 GB reported, 24 GB tier via the snap
    (81559, False),         # H100 80 GB: 79.65 GB reported
    (0, False),             # no GPU / memory unreadable
    (8 * 1024, True),       # 8 GB unified laptop: reserve floors at 4
    (16 * 1024, True),      # 16 GB Apple Silicon: 12 GB budget, not 0
    (36 * 1024, True),      # 36 GB: 4.5 rounds half-to-even -> 4, like Python
    (64 * 1024, True),      # 64 GB: 8
    (96 * 1024, True),      # 96 GB: 12
    (128 * 1024, True),     # GB10 / DGX Spark: 16, 112 GB budget
    (131060, True),         # a GB10 MemTotal a few MiB under 128 GiB
    (192 * 1024, True),     # curve capped at the GB10 figure
]


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash to run install.sh's tier maths")
def test_install_sh_tier_maths_reproduce_tier_budget(tmp_path: Path) -> None:
    """install.sh sources `nvh models tiers --shell` and resolves the tier in
    shell arithmetic; the result must be the tier ``local_models.tier_budget``
    + ``tier_for`` pick for the same pool -- snap, OS-reserve curve and
    half-to-even rounding included -- or the installer pulls a different
    model than every Python ladder recommends."""
    install = (ROOT / "install.sh").read_text(encoding="utf-8")
    snippet = tmp_path / "local-model-tiers.sh"
    snippet.write_text(lm.tier_table_shell(), encoding="utf-8", newline="\n")
    lines = ["set -eu", f"source '{snippet.as_posix()}'", _install_sh_functions(install, _TIER_MATH_FUNCTIONS)]
    for pool_mb, unified in _TIER_MATH_CASES:
        lines.append(
            f"NVH_GPU_POOL_MB={pool_mb} NVH_GPU_UNIFIED={int(unified)}; resolve_local_model_tier; "
            f'echo "{pool_mb} {int(unified)} $NVH_MODEL_BUDGET_GB $NVH_TIER_INDEX $NVH_TIER_LABEL"'
        )
    script = tmp_path / "tier-maths.sh"
    script.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    proc = subprocess.run(["bash", script.as_posix()], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    rows = [line.split() for line in proc.stdout.splitlines() if line.strip()]
    assert len(rows) == len(_TIER_MATH_CASES), proc.stdout
    for (pool_mb, unified), (got_pool, got_unified, got_budget, got_index, got_label) in zip(
        _TIER_MATH_CASES, rows, strict=True,
    ):
        assert (int(got_pool), int(got_unified)) == (pool_mb, int(unified))
        rows_py = [SimpleNamespace(vram_mb=pool_mb, unified_memory=unified)] if pool_mb else []
        budget = lm.tier_budget(rows_py, None)
        tier = lm.tier_for(budget)
        assert int(got_index) == lm.LOCAL_MODEL_TIERS.index(tier), (pool_mb, unified, tier.label)
        assert got_label == tier.label, (pool_mb, unified)
        # The shell budget is the snapped whole-GB figure the tier compare uses.
        assert int(got_budget) == int(budget.budget_gb + lm.TIER_SNAP_GB), (pool_mb, unified)


def test_windows_and_mac_installers_read_the_tier_table() -> None:
    """install.ps1 / install-mac.sh ask the installed nvh for this machine's
    chat pick (`nvh models tiers --pick chat`) instead of carrying a ladder of
    their own; the Mac pool is unified (hw.memsize), so it is passed in and
    the table takes its OS reserve off it exactly as it does for a GB10.
    Both write nvh's own template (generate_default_config()) and then rewrite
    the whole Ollama default_model line with that pick; neither carries YAML
    or a placeholder of its own, and each switches the Ollama stanza on only
    where it sets Ollama up (an NVIDIA GPU on Windows, Apple Silicon on a Mac),
    tier pick or not.
    """
    for name in ("install.ps1", "install-mac.sh"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "models tiers --pick chat" in text, name
        # 0.45 (Wave 4b): no installer carries config YAML; the venv Python
        # renders generate_default_config() and the installer rewrites the
        # whole `default_model: ollama/...` line (the regex fragment below).
        assert "__NVH_DEFAULT_OLLAMA_MODEL__" not in text, name
        assert (
            "from nvh.config.settings import generate_default_config; "
            "import sys; sys.stdout.write(generate_default_config())"
        ) in text, name
        assert "nvh config init" in text, name
        assert "CFGEOF" not in text, name
        assert re.search(r"^\s*default_model:", text, re.M) is None, name
        assert "default_model:\\s*[" in text, name
        code = _shell_code_only(text)
        for tag in (*lm.all_tags(), *RETIRED_TAGS):
            assert not _tag_in_code(tag, code), f"{name} hard-codes {tag!r}"
    mac = (ROOT / "install-mac.sh").read_text(encoding="utf-8")
    assert '--unified-gb "$MEM_GB"' in mac
    assert "hw.memsize" in mac
    assert "write_default_config" in mac
    assert 'if [ "$APPLE_SILICON" = "true" ]; then OLLAMA_STANZA_ENABLE=1; fi' in mac
    assert (
        'if set_config_ollama_model "$NVH_CONFIG/config.yaml" "$DEFAULT_OLLAMA_MODEL" "$OLLAMA_STANZA_ENABLE"; then'
    ) in mac
    assert '"    type: ollama\\n    enabled: false"' in mac
    ps1 = (ROOT / "install.ps1").read_text(encoding="utf-8")
    assert "-EnableOllama:([bool]$GPU_NAME)" in ps1
    # Windows PowerShell 5.1's `Set-Content -Encoding UTF8` writes a BOM that
    # nvh's locale-codec loader would read into the first key; the installer
    # writes UTF-8 without one and takes the path literally.
    assert "[System.IO.File]::WriteAllLines" in ps1
    assert "New-Object System.Text.UTF8Encoding $false" in ps1
    writer = re.search(r"^function Write-NvhDefaultConfig \{\n.*?^\}\n", ps1, re.M | re.S)
    assert writer and "Set-Content" not in writer.group(0)
    assert "Test-Path -LiteralPath $configFile" in ps1


_OLLAMA_REWRITE_HEREDOC = re.compile(
    r"^set_config_ollama_model\(\) \{\n.*?<<'PY'\n(?P<py>.*?)\nPY\n", re.M | re.S
)


@pytest.mark.parametrize("name", ["install.sh", "install-mac.sh"])
@pytest.mark.parametrize(
    ("model", "enable"),
    [("picked-tag:7b", "1"), ("picked-tag:7b", "0"), ("", "1"), ("", "0")],
)
def test_installer_ollama_rewrite_touches_only_the_ollama_stanza(
    tmp_path: Path, name: str, model: str, enable: str,
) -> None:
    """The Python post-step install.sh / install-mac.sh run on the rendered
    template (the heredoc inside set_config_ollama_model, executed here as the
    installer does) rewrites the Ollama `default_model` line to the shell's
    tier pick when one resolved and, with the enable flag, flips only the
    Ollama stanza's `enabled: false`, tier pick or not; every other line of
    generate_default_config() -- the cloud stanzas from the spec table
    included -- is byte-identical, and no temp file is left behind."""
    from nvh.config.settings import generate_default_config

    text = (ROOT / name).read_text(encoding="utf-8")
    match = _OLLAMA_REWRITE_HEREDOC.search(text)
    assert match, f"{name} no longer embeds the Ollama rewrite"
    cfg = tmp_path / "config.yaml"
    template = generate_default_config()
    cfg.write_text(template, encoding="utf-8", newline="\n")
    env = {**os.environ, "CFG": str(cfg), "MODEL": model, "ENABLE": enable}
    # bash feeds the heredoc to python as the UTF-8 bytes of the file, so the
    # stdin encoding is pinned rather than left to this box's locale.
    proc = subprocess.run(
        [sys.executable, "-"], input=match.group("py"), env=env,
        capture_output=True, encoding="utf-8", timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert [p.name for p in tmp_path.iterdir()] == ["config.yaml"], "no temp file left behind"
    before = template.split("\n")
    after = cfg.read_text(encoding="utf-8").split("\n")
    assert len(after) == len(before)
    ollama_lines = [i for i, line in enumerate(before) if re.match(r"^\s*default_model:\s*ollama/", line)]
    assert len(ollama_lines) == 1
    enabled_lines = [
        i for i, line in enumerate(before)
        if i and before[i - 1].strip() == "type: ollama" and line.strip() == "enabled: false"
    ]
    assert len(enabled_lines) == 1
    for i, (old, new) in enumerate(zip(before, after, strict=True)):
        if i == ollama_lines[0] and model:
            assert new == f'    default_model: "ollama/{model}"', (name, i)
        elif i == enabled_lines[0] and enable == "1":
            assert new == "    enabled: true", (name, i)
        else:
            assert new == old, (name, i)


def test_install_ollama_startup_has_health_wait_and_logging() -> None:
    """install.sh must NOT use the racy ``ollama serve &>/dev/null & sleep N``
    pattern. The previous code silently lost startup errors AND moved on
    before the daemon bound :11434, so the WebUI later showed "Ollama not
    running on 11434 — falling back to cloud providers" on rigs where
    Ollama just needed another 5 seconds to come up.
    """
    install = (ROOT / "install.sh").read_text(encoding="utf-8")

    # The helper that replaces the racy pattern.
    assert "start_ollama_with_health_wait" in install
    # Log redirect (not &>/dev/null) so startup errors are diagnosable.
    assert "ollama.log" in install
    # `nohup` + `disown` so the daemon survives install.sh's exit.
    assert "nohup" in install and "disown" in install
    # Real poll loop with a real timeout knob.
    assert "NVH_OLLAMA_BOOT_TIMEOUT" in install
    assert "/api/tags" in install


def test_nvh_webui_detects_and_restarts_stale_api() -> None:
    """`nvh webui` must HTTP-probe an existing API on the port instead of
    accepting any TCP listener as healthy. Verified empirically 2026-05-20:
    a stale `nvh serve` whose engine failed to initialize at startup will
    keep accepting connections, return HTTP 500 on /v1/health, and block
    the WebUI's red API-offline banner from clearing — even after the
    underlying config corruption is repaired. The TCP-only check used
    before this fix couldn't tell the difference.

    The helpers were promoted to module level in nvh/cli/services.py so
    the new ``nvh services`` command + tests can use them; ``nvh webui``
    now imports them by name. Both files are checked here so neither side
    of the contract can silently regress.
    """
    cli = (ROOT / "nvh" / "cli" / "main.py").read_text(encoding="utf-8")
    services = (ROOT / "nvh" / "cli" / "services.py").read_text(encoding="utf-8")

    # The health probe + stale-kill helpers now live as module-level
    # functions in nvh.cli.services. The exact invariants:
    assert "def api_healthy(" in services
    assert "/v1/health" in services
    assert "engine_initialized" in services
    # Stale-process kill path for both Linux (fuser) and macOS (lsof).
    assert "def kill_stale_api(" in services
    assert "fuser" in services and "-iTCP:" in services

    # ``nvh webui`` must still use them — the import contract pins the
    # call sites so a future refactor that drops the helpers will trip
    # this test instead of silently breaking PR #65's behavior.
    assert "from nvh.cli.services import api_healthy" in cli
    assert "from nvh.cli.services import kill_stale_api" in cli
    # The decision branch: unhealthy existing API gets killed + restarted,
    # not silently accepted.
    assert "Existing API on" in cli
    assert "is unhealthy" in cli


def test_install_detects_port_conflicts_before_starting_services() -> None:
    """install.sh must probe the SET of ports the stack needs BEFORE it
    starts services — 3000/3001/3002 (WebUI cascade), 8000 (API), 11434
    (Ollama). PR #65's _api_healthy and #66's start_ollama_with_health_wait
    each fix one service in isolation; this is the top-level guard the
    owner asked for after the user-reported port-8000-stale-listener
    incident on 2026-05-20.

    Classifications: OK (empty or healthy nvHive), STALE (process name
    matches one of ours but health probe fails — kill + restart), FOREIGN
    (somebody else's process — abort with exit 2 unless override is set).
    """
    install = (ROOT / "install.sh").read_text(encoding="utf-8")

    # The bash function the owner specifically named.
    assert "detect_port_conflicts" in install
    # And it must actually be CALLED, not just defined.
    assert install.count("detect_port_conflicts") >= 2

    # The full port set — all five must appear in the bash port list so
    # nobody can silently drop one in a refactor.
    assert 'NVH_PORTS_TO_CHECK="3000 3001 3002 8000 11434"' in install

    # The override knob for power users / CI environments.
    assert "NVH_PORT_CONFLICT_KILL_FOREIGN" in install

    # Health-probe contract mirrors _api_healthy() in nvh/cli/main.py:
    # GET /v1/health for 8000, GET /api/tags for 11434.
    assert "/v1/health" in install
    assert "/api/tags" in install
    # And the macOS fallback pattern from _kill_stale_api — lsof + kill,
    # plus fuser for Linux. Both must be present.
    assert "fuser" in install
    assert "lsof -nP -iTCP" in install

    # The four status classifications all surface in the output table so
    # the user can read the state at a glance.
    for status in ("OK", "STALE", "FOREIGN"):
        assert status in install

    # Call site is wired before the rest of the install runs — find both
    # the call and a downstream service-start anchor, and assert ordering.
    call_idx = install.index("\ndetect_port_conflicts\n")
    # `start_ollama_with_health_wait` is invoked later when Ollama gets
    # spawned; the port check must precede every service-start call site.
    first_ollama_start = install.index("start_ollama_with_health_wait \"$OLLAMA_BIN\"")
    assert call_idx < first_ollama_start, (
        "detect_port_conflicts must run BEFORE start_ollama_with_health_wait"
    )


def test_nvh_services_cli_is_registered_and_documented() -> None:
    """`nvh services` codifies the startup order across all three local
    services (Ollama → API → WebUI). The command + its three subcommands
    must be wired into the typer app, and the dependency contract must be
    documented so refactoring requires an intentional update.
    """
    cli = (ROOT / "nvh" / "cli" / "main.py").read_text(encoding="utf-8")
    services = (ROOT / "nvh" / "cli" / "services.py").read_text(encoding="utf-8")
    doc = (ROOT / "docs" / "MAINTAINERS.md").read_text(encoding="utf-8")

    # Typer wiring — subapp + the three canonical subcommands.
    assert "services_app = typer.Typer(" in cli
    assert 'app.add_typer(services_app, name="services"' in cli
    # `status` is a hidden alias since 0.42 (`nvh status` shows the same table).
    assert '@services_app.command("status", hidden=True)' in cli
    assert '@services_app.command("start")' in cli
    assert '@services_app.command("restart")' in cli
    # `nvh services` (no subcommand) defaults to status via the callback.
    assert "invoke_without_command=True" in cli
    assert "ctx.invoked_subcommand is None" in cli

    # Orchestration helpers must exist and gate on real health, not TCP.
    assert "def snapshot(" in services
    assert "def start_pipeline(" in services
    assert "def restart_pipeline(" in services
    assert "def ollama_healthy(" in services
    assert "def webui_port_listening(" in services

    # The doc covers the dependency graph, the env knobs, and the
    # cross-PR pointer back to #65/#66 that this command consolidates.
    assert "Ollama" in doc and "API" in doc and "WebUI" in doc
    assert "11434" in doc and "8000" in doc and "3000" in doc
    assert "/api/tags" in doc
    assert "/v1/health" in doc
    assert "engine_initialized" in doc
    assert "NVH_OLLAMA_BOOT_TIMEOUT" in doc
    assert "NVH_API_BOOT_TIMEOUT" in doc
    assert "NVH_WEBUI_BOOT_TIMEOUT" in doc
    # Pointer to the foundation PRs (#65, #66) so future readers know
    # which fixes this command consolidates.
    assert "#65" in doc and "#66" in doc


def test_setup_page_surfaces_startup_autopilot_status() -> None:
    setup_page = (ROOT / "web" / "app" / "setup" / "page.tsx").read_text(encoding="utf-8")

    assert "AI Wizard Launch Check" in setup_page
    assert "Download starts in" in setup_page
    assert "Cancel Download" in setup_page
    assert "Skip Model Download" in setup_page
    assert "Progress is shown in Setup Jobs" in setup_page


def test_setup_has_canonical_workspace_state_and_runtime_doctor() -> None:
    server = (ROOT / "nvh" / "api" / "server.py").read_text(encoding="utf-8")
    workspace_state = (ROOT / "nvh" / "integrations" / "diagnostics" / "workspace_state.py").read_text(encoding="utf-8")
    studio_packs = (ROOT / "nvh" / "integrations" / "installs" / "studio_packs.py").read_text(encoding="utf-8")
    setup_page = (ROOT / "web" / "app" / "setup" / "page.tsx").read_text(encoding="utf-8")
    api = (ROOT / "web" / "lib" / "api.ts").read_text(encoding="utf-8")

    assert "/v1/setup/workspace-state" in server
    assert "/v1/setup/runtime-doctor" in server
    assert "def workspace_state" in workspace_state
    assert "def ollama_runtime_doctor" in studio_packs
    assert "health_score" in workspace_state
    assert "getWorkspaceState" in api
    assert "WorkspaceStateReport" in setup_page
    assert "Copy Support Report" in setup_page


def test_linux_installer_advertises_gpu_capability_matrix_and_opt_in_staging() -> None:
    """install.sh must surface the per-VRAM-tier capability matrix on every
    GPU install, and stage ComfyUI / speech / music packs behind the
    opt-in NVH_INSTALL_FULL_CAPABILITY=1 knob. See docs/MODELS.md for the
    source of truth.
    """
    install = (ROOT / "install.sh").read_text(encoding="utf-8")

    # The helpers that map a VRAM tier to capability tokens and pack ids.
    assert "nvh_capability_tiers_for_vram" in install
    assert "nvh_capability_to_pack_ids" in install
    assert "nvh_capability_human_label" in install
    assert "stage_full_capability_for_vram_tier" in install
    assert "print_capability_summary" in install

    # Each VRAM tier in the matrix must be represented.
    assert '"$vram" -ge 8' in install
    assert '"$vram" -ge 12' in install
    assert '"$vram" -ge 16' in install
    assert '"$vram" -ge 24' in install
    assert '"$vram" -ge 40' in install

    # Capability tokens documented in docs/MODELS.md.
    assert "vision-chat" in install
    assert "image-gen-starter" in install
    assert "image-edit" in install
    assert "image-control" in install
    assert "video-gen" in install
    assert "video-gen-pro" in install
    assert "speech-lab" in install
    assert "music-gen" in install

    # The pack ids must be ones that actually exist in studio_packs.py;
    # cross-checked by test_capability_pack_ids_exist_in_studio_packs.
    assert "comfyui-power-nodes" in install
    assert "music-producer-lab" in install
    assert "ace-step-music" in install

    # Default is opt-in; the env knob is documented and the inline-pull
    # opt-in is a SEPARATE knob so the marker-only case stays safe.
    assert "NVH_INSTALL_FULL_CAPABILITY" in install
    assert "NVH_INSTALL_FULL_CAPABILITY_DOWNLOAD" in install
    # The summary is printed on every GPU install (advisory, no download).
    assert "print_capability_summary" in install
    assert "GPU capabilities at" in install

    # Honesty banner: Nemotron Omni is a multimodal LLM, not an image
    # generator or speech synthesizer. Documented in MODELS.md;
    # not asserted in install.sh but the doc must exist.
    matrix_doc = ROOT / "docs" / "MODELS.md"
    assert matrix_doc.is_file(), "docs/MODELS.md must exist"
    matrix_text = matrix_doc.read_text(encoding="utf-8")
    assert "What is \"Nemotron Omni\", really?" in matrix_text
    assert "NVH_INSTALL_FULL_CAPABILITY" in matrix_text


def test_capability_pack_ids_exist_in_studio_packs() -> None:
    """The pack ids the install.sh capability advisor references must be
    real studio packs. Catches typos in install.sh before they ship.
    """
    install = (ROOT / "install.sh").read_text(encoding="utf-8")
    studio = (ROOT / "nvh" / "integrations" / "installs" / "studio_packs.py").read_text(encoding="utf-8")

    # Pack ids referenced from nvh_capability_to_pack_ids in install.sh.
    for pack_id in ("comfyui-power-nodes", "music-producer-lab", "ace-step-music"):
        assert pack_id in install, f"install.sh must reference {pack_id}"
        assert f'id="{pack_id}"' in studio, (
            f"studio_packs.py must define a StudioPack with id={pack_id!r}"
        )


def test_linux_start_launcher_prefers_block_backed_home_over_dot_nvh() -> None:
    launch = (ROOT / "start-linux.sh").read_text(encoding="utf-8")

    assert 'printf \'%s\\n\' "$HOME/nvhive"' in launch
    assert 'home_free="$(free_gb_for_path "$HOME")"' in launch
    # Fallback to $HOME/.nvh is now gated behind NVH_ALLOW_EPHEMERAL=1 so
    # students on ephemeral cloud-desktop OS disks don't silently lose
    # models/configs on reconnect. See the preflight in start-linux.sh.
    assert 'fallback_home="$HOME/.nvh"' in launch
    assert 'NVH_ALLOW_EPHEMERAL' in launch
    assert 'exit 2' in launch


def test_workstation_local_ai_uses_hardened_studio_pack_path() -> None:
    cli = (ROOT / "nvh" / "cli" / "main.py").read_text(encoding="utf-8")
    local_ai_block = cli.split("if with_local_ai:", 1)[1].split("if with_comfyui:", 1)[0]

    assert 'install_studio_packs(["rootless-ollama"]' in local_ai_block
    assert "model_catalog_with_status" in local_ai_block
    assert "install_studio_models(model_ids" in local_ai_block
    assert "from nvh.cli.setup import _ensure_ollama" not in local_ai_block
    assert "_pull_model" not in local_ai_block


def test_linux_installer_verifies_rootless_ollama_binary() -> None:
    install = (ROOT / "install.sh").read_text(encoding="utf-8")

    assert "install_rootless_ollama_binary" in install
    assert "ollama_binary_valid" in install
    assert "ollama-linux-%s.tar.zst" in install
    assert "ollama-linux-%s.tgz" in install
    assert "NVH_OLLAMA_VERSION" in install
    assert "NVH_OLLAMA_URL" in install
    assert "github.com/ollama/ollama/releases" in install
    assert "_extract_ollama_archive" in install
    assert "tar -xzf" not in install
    assert '"$bin" --version' in install
    assert "ollama-linux-amd64 -o \"$OLLAMA_BIN\"" not in install


def test_linux_uninstaller_is_rootless_and_supports_purge_reset() -> None:
    uninstall = (ROOT / "uninstall.sh").read_text(encoding="utf-8")

    assert "--purge" in uninstall
    assert "--dry-run" in uninstall
    assert "sudo" not in uninstall
    assert "apt " not in uninstall
    assert "safe_to_remove_home" in uninstall
    assert 'remove_path "$NVH_HOME"' in uninstall
    assert "keep models/config/projects" in uninstall


def test_webui_has_system_console_with_log_tail_and_restart_api_bridge() -> None:
    """The SystemConsole is the visible-in-WebUI fix for "the API is down so
    the user has to run `nvh serve` in a terminal." It must:

      1. Exist as a top-level component mounted in LayoutShell (both chat/
         setup branches AND the main shell branch — chat is the first page
         a fresh-install user sees, so it's the most important one).
      2. Tail log files via /api/logs (a Next.js route that reads
         $NVH_HOME/logs/*.log from disk — DOES NOT depend on the FastAPI
         server, so it works when the API is dead).
      3. Offer a [Restart API] action that POSTs /api/services/start-api,
         which spawns `nvh serve` rootlessly via Node child_process.
      4. Offer a [Doctor] action that hits /api/services/doctor.

    The point is "users never need a terminal." If any of these break,
    we've regressed the rootless out-of-the-box promise.
    """
    console = (ROOT / "web" / "components" / "SystemConsole.tsx").read_text(encoding="utf-8")
    layout = (ROOT / "web" / "components" / "LayoutShell.tsx").read_text(encoding="utf-8")
    logs_route = (ROOT / "web" / "app" / "api" / "logs" / "route.ts").read_text(encoding="utf-8")
    start_api_route = (
        ROOT / "web" / "app" / "api" / "services" / "start-api" / "route.ts"
    ).read_text(encoding="utf-8")
    doctor_route = (
        ROOT / "web" / "app" / "api" / "services" / "doctor" / "route.ts"
    ).read_text(encoding="utf-8")

    # 1. Mounted on every shell branch — chat/setup AND main.
    assert "import SystemConsole" in layout
    # The mount appears twice (chat/setup branch + main branch).
    assert layout.count("<SystemConsole />") >= 2

    # 2. The console reads via /api/logs and supports the 4 expected sources.
    assert "/api/logs?source=" in console
    for source in ("api", "webui", "ollama", "install"):
        assert f"'{source}'" in console or f'"{source}"' in console
    # The logs route reads $NVH_HOME/logs/*.log from disk, not FastAPI.
    assert "api-server.log" in logs_route
    assert "webui-bootstrap.log" in logs_route
    assert "ollama.log" in logs_route
    assert "install.log" in logs_route
    assert "NVH_LOGS" in logs_route or "NVH_HOME" in logs_route
    # Read-only — no spawn/exec in the logs route.
    assert "child_process" not in logs_route

    # 3. Restart API bridge — POST, child_process.spawn, rootless contract.
    assert "/api/services/start-api" in console
    assert "export async function POST" in start_api_route
    assert "spawn(" in start_api_route
    assert "'serve'" in start_api_route or '"serve"' in start_api_route
    # Rootless contract: NEVER acquire sudo / change user.
    assert "sudo" not in start_api_route
    # Detached so the API survives the request handler.
    assert "detached: true" in start_api_route
    # Binary resolution comes from @/lib/nvh-bridge — see
    # test_nvh_bridge_resolver_does_not_treat_nvh_bin_dir_as_executable
    # for the per-resolver assertions on NVH_BIN_EXE / NVH_BIN / venv paths.
    assert "@/lib/nvh-bridge" in start_api_route

    # 4. Diagnostics bridge — runs `nvh status --deep --json` (0.42; `nvh
    # doctor` is a hidden alias) and returns the parsed report.
    assert "/api/services/doctor" in console
    assert "'status'" in doctor_route and "'--deep'" in doctor_route
    assert "--json" in doctor_route
    assert "execFile" in doctor_route
    # Bounded execution time — doctor can hang on provider key validation.
    assert "timeout:" in doctor_route


def test_api_health_banner_points_users_at_in_webui_console_not_terminal() -> None:
    """When the API is offline, the banner must NOT tell users to "run nvh
    serve in a terminal" — that breaks the out-of-the-box rootless promise.
    It should point them at the SystemConsole's [Restart API] button.
    """
    banner = (ROOT / "web" / "components" / "ApiHealthBanner.tsx").read_text(encoding="utf-8")

    # Negative: the old "run in a terminal" hint is gone.
    assert "in a terminal" not in banner
    # Positive: the new copy points at the in-WebUI control.
    assert "Restart API" in banner
    assert "System Console" in banner
    # Banner sits below the SystemConsole's collapsed bar (32 + 24 = 56px).
    assert "top: '56px'" in banner


def test_install_sh_tees_full_run_to_install_log_for_webui_surface() -> None:
    """install.sh must write its full stdout+stderr to
    $NVH_LOGS/install.log so the SystemConsole's Install tab has something
    to show. The redirect must happen AFTER mkdir creates $NVH_LOGS but
    BEFORE the banner output — earlier and the log file doesn't exist yet,
    later and we miss the install header.
    """
    install = (ROOT / "install.sh").read_text(encoding="utf-8")

    # Process substitution + tee -a to install.log.
    assert 'tee -a "$NVH_LOGS/install.log"' in install
    # Must redirect both stdout and stderr (2>&1 right after the tee).
    assert 'exec > >(tee -a "$NVH_LOGS/install.log") 2>&1' in install
    # Marker line so users can tell runs apart.
    assert "=== nvHive install starting at" in install


def test_debug_report_button_aggregates_everything_for_phone_sharing() -> None:
    """The DebugReportButton is the "one-click show me everything" surface
    the user can photograph with a phone and share. It must:

      1. Live in the bottom-left of every page (mounted in both LayoutShell
         branches — chat/setup AND the main shell). Bottom-left is the
         chosen position so it doesn't collide with the SystemConsole at
         top or any of the right-aligned theme/sidebar controls.
      2. Pull from /api/debug/report which aggregates API health, Ollama
         health, log tails, doctor output, and env into one JSON payload.
      3. Render the payload as a phone-readable monospace report with
         section headers and pattern-matched suggestions so a screenshot
         crop is still useful.
      4. Support Copy-to-clipboard so the user has a paste option too.

    The aggregator route runs all probes in parallel (one bounded wall-time)
    and includes a `diagnose()` step that pattern-matches common failures
    (ImportError, EADDRINUSE, engine_initialized: false, etc.) into
    actionable hints — turning 80 lines of log into 3 lines of "looks like
    X — try Y."
    """
    btn = (ROOT / "web" / "components" / "DebugReportButton.tsx").read_text(encoding="utf-8")
    layout = (ROOT / "web" / "components" / "LayoutShell.tsx").read_text(encoding="utf-8")
    report_route = (
        ROOT / "web" / "app" / "api" / "debug" / "report" / "route.ts"
    ).read_text(encoding="utf-8")

    # 1. Mounted in both shell branches.
    assert "import DebugReportButton" in layout
    assert layout.count("<DebugReportButton />") >= 2
    # Bottom-left fixed position.
    assert "left-3 bottom-3" in btn
    assert 'fixed left-3 bottom-3' in btn

    # 2. Fetches the aggregator + shows the result.
    assert "/api/debug/report" in btn
    # The aggregator parallelizes its probes.
    assert "Promise.all" in report_route
    # Covers all four log sources the SystemConsole knows about.
    for filename in ("api-server.log", "webui-bootstrap.log", "ollama.log", "install.log"):
        assert filename in report_route
    # Probes API + Ollama.
    # 127.0.0.1, not localhost: Node resolves localhost to ::1 first on Windows 11 (0.47).
    assert "127.0.0.1:8000/v1/health" in report_route
    assert "127.0.0.1:11434/api/tags" in report_route
    # Runs nvh doctor --json with a bounded timeout.
    assert "doctor" in report_route and "--json" in report_route
    assert "timeout:" in report_route
    # Same rootless binary resolution as the other bridge routes — comes
    # from the shared @/lib/nvh-bridge module (see
    # test_nvh_bridge_resolver_does_not_treat_nvh_bin_dir_as_executable).
    assert "@/lib/nvh-bridge" in report_route

    # 3. Pattern-matched diagnostics.
    assert "diagnose(" in report_route
    assert "ImportError" in report_route
    assert "engine_initialized" in report_route
    assert "EADDRINUSE" in report_route

    # 4. Copy-to-clipboard for users on devices without easy screenshot.
    assert "clipboard" in btn.lower()
    assert "Copy" in btn


def test_nvh_bridge_resolver_does_not_treat_nvh_bin_dir_as_executable() -> None:
    """Regression for the EACCES bug surfaced on a real-rig debug-report
    photo 2026-05-21:

        binary=/home/kiosk/nvhive/bin  ran=false  fmt=error
        stderr: spawn /home/kiosk/nvhive/bin EACCES

    install.sh exports NVH_BIN as the rootless bin DIRECTORY
    ($NVH_HOME/bin), not the `nvh` executable. The previous bridge
    resolver checked `fs.access(NVH_BIN, X_OK)` which succeeds for
    traversable directories (X_OK on a dir = "can list entries"), so it
    returned the directory string and every spawn/execFile failed.

    The fix consolidates resolution into web/lib/nvh-bridge.ts which:
      1. Uses fs.stat() + !isDirectory() so directories never pass the
         executable-file check.
      2. Honors NVH_BIN_EXE as the explicit FILE override.
      3. Treats NVH_BIN as a DIRECTORY — looks for `nvh` inside it.
      4. Falls through canonical rootless install paths.

    All three bridge routes (start-api, doctor, debug/report) must import
    from the shared module, not duplicate the resolver logic.
    """
    bridge = (ROOT / "web" / "lib" / "nvh-bridge.ts").read_text(encoding="utf-8")
    start_api = (
        ROOT / "web" / "app" / "api" / "services" / "start-api" / "route.ts"
    ).read_text(encoding="utf-8")
    doctor = (
        ROOT / "web" / "app" / "api" / "services" / "doctor" / "route.ts"
    ).read_text(encoding="utf-8")
    debug_report = (
        ROOT / "web" / "app" / "api" / "debug" / "report" / "route.ts"
    ).read_text(encoding="utf-8")

    # The shared module exists + exports the right surface.
    assert "export async function resolveNvhBinary" in bridge
    assert "export function nvhHome" in bridge
    assert "export function nvhLogsDir" in bridge

    # The isFile() check is the load-bearing fix. fs.access alone is what
    # caused the bug — verify we use stat + isFile() instead.
    assert "isFile()" in bridge
    # Belt-and-suspenders: the X_OK check is still here to catch
    # non-executable files (e.g. a stale config someone named `nvh`).
    assert "X_OK" in bridge

    # Resolution order documented + implemented.
    assert "NVH_BIN_EXE" in bridge  # explicit file override
    assert "NVH_BIN" in bridge  # treated as directory
    assert "venv/bin/nvh" in bridge or "'venv', 'bin', 'nvh'" in bridge

    # All three bridge routes import from the shared module — no per-route
    # copy of the resolver logic that could drift.
    assert "from '@/lib/nvh-bridge'" in start_api
    assert "from '@/lib/nvh-bridge'" in doctor
    assert "from '@/lib/nvh-bridge'" in debug_report
    # Negative: the buggy `fs.access(NVH_BIN, X_OK)` pattern is gone from
    # every route file (lives only in the shared module now, and only
    # against candidates that are already known to be files).
    for route_src in (start_api, doctor, debug_report):
        # The route bodies should no longer have their own resolveNvhBinary.
        assert "async function resolveNvhBinary" not in route_src


def test_nvh_webui_daemonizes_api_for_terminal_close_survival() -> None:
    """The API auto-started by `nvh webui` must survive `nvh webui` exit,
    install terminal close, and SIGHUP. Real-rig 2026-05-21: photo 2
    showed API UP at install completion, photo 3 ~30 seconds later showed
    API DOWN — because the previous code terminated the API subprocess
    in the `finally` block when `nvh webui` exited.

    The fix (same rootless-daemon pattern as Ollama in PR #66):
      1. `start_new_session=True` so the API is its own session leader
         (setsid()) and doesn't receive SIGHUP from the install terminal.
      2. `stdin=subprocess.DEVNULL` so it has no tty to lose.
      3. The finally-block must NOT call api_proc.terminate() — that's
         the regression the previous code shipped.
    """
    cli = (ROOT / "nvh" / "cli" / "main.py").read_text(encoding="utf-8")

    # The three load-bearing args on the API Popen call.
    assert "start_new_session=True" in cli
    assert "stdin=subprocess.DEVNULL" in cli

    # The finally-block must not terminate the API. We look for the
    # specific anti-pattern: `api_proc.terminate()` inside a finally
    # block that runs after `subprocess.run(command, cwd=web_dir`.
    assert "api_proc.terminate()" not in cli
    # The new behavior surfaces the daemon's pid + log path so the user
    # has a path to stop it later.
    assert "API left running in background" in cli
    assert "nvh services stop" in cli


def test_webui_readiness_requires_engine_initialized_not_just_tcp() -> None:
    """The post-spawn API readiness wait must require full /v1/health
    success + engine_initialized: true, not just TCP-listening. A stale
    process whose engine crashed during init holds the port and answers
    TCP but returns HTTP 500 on /v1/health — that's the exact failure
    mode PR #65 added _api_healthy to detect, and the wait loop must
    use it instead of the TCP-only _api_reachable.
    """
    cli = (ROOT / "nvh" / "cli" / "main.py").read_text(encoding="utf-8")

    # Find the wait loop and verify it calls _api_healthy.
    wait_block = cli.split(
        "Cold-import time for FastAPI + nvh providers on a fresh", 1,
    )[1].split("Surface the local LLM runtime state", 1)[0]
    assert "_api_healthy(api_port)" in wait_block
    # The success message names what we actually verified.
    assert "engine initialized" in wait_block.lower()
    # On wait timeout, dump the api-server.log tail so the SystemConsole's
    # Install tab + the install.log file both see the cause.
    assert "api-server.log tail" in wait_block


def test_system_console_silently_auto_restarts_api_when_down() -> None:
    """The user explicitly said: "we do not want the user to have to click
    it should all just work out the box." When the API is confirmed-down
    for several consecutive probes, the SystemConsole must silently POST
    /api/services/start-api on its own — no button click required.

    The auto-restart must be:
      - Triggered only after 3+ consecutive failures (~24s) so a normal
        cold-start grace window doesn't restart-storm us.
      - Rate-limited so we don't restart-loop a fundamentally broken
        install (2-min minimum gap, 3 attempts per session max).
      - Quiet — no banner, no modal, just an actionMessage line.
    """
    console = (ROOT / "web" / "components" / "SystemConsole.tsx").read_text(encoding="utf-8")

    # The three thresholds must all exist.
    assert "AUTO_RESTART_FAILURES_THRESHOLD" in console
    assert "AUTO_RESTART_MIN_GAP_MS" in console
    assert "AUTO_RESTART_MAX_ATTEMPTS" in console
    # The threshold values must match the design contract.
    assert "AUTO_RESTART_FAILURES_THRESHOLD = 3" in console
    assert "AUTO_RESTART_MIN_GAP_MS = 120_000" in console
    assert "AUTO_RESTART_MAX_ATTEMPTS = 3" in console
    # The auto-restart calls the same bridge route the manual button
    # does — not a separate code path that could drift.
    assert "method: 'POST'" in console
    assert "/api/services/start-api" in console
    # The maybe-restart gate must run on every probe.
    assert "maybeAutoRestart" in console
    # Recovery resets the counter so a later outage starts fresh.
    assert "apiFailuresRef.current = 0" in console


def test_wizard_persona_includes_proactive_repair_instructions() -> None:
    """The user said: "The Wizard agent can also help out if anything is
    broken from a change." The Wizard's system prompt must explicitly
    instruct it to scan workspace state on every turn, detect degraded
    services (Ollama down, missing models, invalid provider keys), call
    the relevant auto-tools inline, and only then answer the user's
    question.
    """
    persona = (
        ROOT / "nvh" / "integrations" / "wizard" / "personality.py"
    ).read_text(encoding="utf-8")

    # The proactive-repair section exists as a labeled block in the persona.
    assert "Proactive repair" in persona
    assert "RUN ON EVERY TURN" in persona
    # The four failure → tool-class mappings. We use natural-language
    # tool-class names (not literal function names like `refresh_models`)
    # so the persona doesn't accidentally appear to mention tools that
    # only show up in the dynamic tools block — see
    # tests/test_wizard_tool_call_parsing.py::
    # test_build_system_prompt_appends_tools_block_when_provided.
    assert "Local-model daemon unreachable" in persona
    assert "workspace-repair tool" in persona
    assert "No local models installed" in persona
    assert "model-refresh tool" in persona
    assert "provider key is missing/invalid" in persona
    assert "key-validation tool" in persona
    # The contract: fix first, then answer.
    assert "Only after you've kicked the repair, answer" in persona
    # The user-facing rationale (so future edits don't accidentally
    # delete this section thinking it's filler).
    assert "everything just works out of the box" in persona


def test_wizard_persona_says_it_is_also_the_chat() -> None:
    """The chat home is the Wizard. Its persona told it one sentence is usually
    enough and that it is a mission-control mentor, and nothing told it that it
    is also the place where people ask for writing: asked for an essay it
    sometimes answered that this was "outside my mission-control bandwidth" and
    sent the user to "the chat interface". The persona now says the work is
    done here, at the length it needs, and that nobody is sent elsewhere.
    """
    persona = (
        ROOT / "nvh" / "integrations" / "wizard" / "personality.py"
    ).read_text(encoding="utf-8")

    assert "You are also the chat:" in persona
    assert "do\n    it here, in full, at the length the task needs" in persona.replace("\r\n", "\n")
    assert "you are the model they are talking to" in persona
    # The brevity rule stays, scoped to status and guidance.
    assert "One sentence is usually enough" in persona


def test_system_console_probe_timeout_matches_probe_interval() -> None:
    """The SystemConsole's /v1/health probe must use a generous-enough
    timeout for cold cloud-GPU rigs. Real-rig photo 2026-05-22 showed a
    healthy /v1/health response took 4694ms on a cold RTX 4080 rig (engine
    init warmup). The previous 2500ms timeout flagged that healthy API as
    down and triggered an unnecessary auto-restart. The fix: bump probe
    timeout to match the 8s probe interval so any response inside one
    cadence counts as "in time."
    """
    console = (ROOT / "web" / "components" / "SystemConsole.tsx").read_text(encoding="utf-8")

    # The named constant exists with the right value.
    assert "PROBE_TIMEOUT_MS = 8_000" in console
    # The probe loop uses the constant, not a hardcoded value.
    assert "setTimeout(() => ctl.abort(), PROBE_TIMEOUT_MS)" in console
    # The old 2500ms timeout is gone from the probe path.
    assert "ctl.abort(), 2500" not in console


def test_system_console_auto_restart_respects_boot_grace_window() -> None:
    """Auto-restart must NOT fire during the first 20s if we've never seen
    the API healthy. Cold cloud VMs need 15-20s for FastAPI imports + engine
    init; restarting during that window just resets the warmup clock. The
    grace window matches ApiHealthBanner.BOOT_GRACE_MS so the two surfaces
    agree on what "still booting" means.

    Once we've seen the API healthy at least once, the grace window no
    longer applies — a LATER outage triggers normal auto-restart logic
    immediately at the failure threshold.
    """
    console = (ROOT / "web" / "components" / "SystemConsole.tsx").read_text(encoding="utf-8")

    # The named constant exists and matches the banner.
    assert "BOOT_GRACE_MS = 20_000" in console
    # Sticky-once-healthy ref so the grace window only applies on first boot.
    assert "everHealthyRef" in console
    # The grace gate fires inside maybeAutoRestart.
    assert "everHealthyRef.current" in console
    assert "now - mountedAtRef.current < BOOT_GRACE_MS" in console
    # The healthy branch flips everHealthyRef so later outages skip the gate.
    assert "everHealthyRef.current = true" in console


def test_doctor_bridge_routes_parse_json_even_on_non_zero_exit() -> None:
    """Real-rig photo 2026-05-22 showed `nvh doctor --json` exit=1 on a
    cloud GPU rig because the "Environment: local/on-prem detected" check
    correctly returns "not detected" — that single failed check makes the
    overall doctor exit code 1, but the JSON output is fully valid and
    contains 4+ passing checks worth showing.

    Both doctor-running routes (/api/services/doctor AND
    /api/debug/report) must parse err.stdout as JSON before declaring
    the report unreadable. Otherwise we hide useful diagnostics behind a
    single failed check.
    """
    doctor_route = (
        ROOT / "web" / "app" / "api" / "services" / "doctor" / "route.ts"
    ).read_text(encoding="utf-8")
    debug_route = (
        ROOT / "web" / "app" / "api" / "debug" / "report" / "route.ts"
    ).read_text(encoding="utf-8")

    for source in (doctor_route, debug_route):
        # Both routes have a catch block that attempts JSON.parse on
        # err.stdout before returning a failure.
        catch_block = source.split("catch (err)", 1)[1]
        assert "e.stdout" in catch_block
        assert "JSON.parse(e.stdout)" in catch_block
        # The successful-parse path returns the report with the non-zero
        # exit code attached, not an error.
        assert "exitCode" in catch_block
    # Doctor route's success-on-non-zero-exit returns format: 'json' with
    # the report content, not the 500 error path.
    assert "format: 'json'" in doctor_route.split("catch (err)", 1)[1]


def test_nvh_webui_announce_message_reflects_daemon_lifecycle() -> None:
    """The console message printed by `nvh webui` after starting the API
    USED to say "auto-started, will stop with Ctrl+C". That was true
    before PR #80 daemonized the API; it's now wrong AND gets captured
    into install.log via the install.sh tee, misleading users who read
    the install log into thinking the API requires the install terminal
    to stay open. The corrected message must reflect the new daemon
    lifecycle.
    """
    cli = (ROOT / "nvh" / "cli" / "main.py").read_text(encoding="utf-8")

    # Negative: the old stale message is gone.
    assert "auto-started, will stop with Ctrl+C" not in cli
    # Positive: new message names the daemon contract.
    assert "daemonized; survives Ctrl+C + terminal close" in cli
    # The trailer ("Press Ctrl+C to stop") was misleading too — it implied
    # Ctrl+C kills everything. Reword to clarify only the WebUI stops.
    assert "Press Ctrl+C to stop the WebUI (the API stays running)" in cli


def test_install_sh_installs_ollama_and_pulls_model_unconditionally() -> None:
    """The single highest-leverage install bug fixed 2026-05-22: the
    "Set up Ollama (local AI)" block USED to be gated on
    `[ -n "$GPU_NAME" ]` (line 1751). On a real cloud GPU rig where
    `nvidia-smi` wasn't on PATH or the userspace NVIDIA tools weren't
    installed, GPU_NAME ended up empty and the entire block — including
    install_rootless_ollama_binary, start_ollama_with_health_wait, and
    pull_nvwizard_model_cli — was skipped. Result: setup page showed
    "Ollama Local AI: MISSING-RUNTIME" on an RTX 4080 rig.

    A second bug compounded it: even on rigs WHERE the gate passed, the
    model-pull was deferred to the WebUI via an `elif should_launch_webui;
    then echo "WebUI will show…"` branch. The WebUI launch path is
    `nvh workstation --launch -y` which doesn't imply --with-local-ai, so
    the deferred pull never happened. Result: no model, Wizard had
    nothing to route to.

    Both gates must stay gone. This test is the regression net for the
    next "Wizard isn't working after install" support ticket — if these
    asserts fail, the install path silently broke again.
    """
    install = (ROOT / "install.sh").read_text(encoding="utf-8")

    # The Ollama-install block exists.
    assert "install_rootless_ollama_binary" in install
    assert "start_ollama_with_health_wait" in install
    assert "pull_nvwizard_model_cli" in install

    # The narrative comment naming the regression survives in source so
    # future edits know why this code path is unconditional.
    assert "ALWAYS, on every Linux install" in install

    # Negative: the gates that caused the failures are gone.
    #
    # The new code path looks like:
    #     # Set up Ollama (local AI) — ALWAYS, on every Linux install
    #     <comment block>
    #     OLLAMA_BIN="$NVH_BIN/ollama"
    #     install_rootless_ollama_binary || OLLAMA_BIN=""
    #
    # Verify the lines immediately around `OLLAMA_BIN="$NVH_BIN/ollama"`
    # at the install-site (NOT the function definition far above) sit at
    # column 0 — no indentation, no `if` wrapping.
    install_block = install.split(
        "# Set up Ollama (local AI) — ALWAYS, on every Linux install", 1,
    )[1].split("# Show the full capability matrix", 1)[0]
    # The OLLAMA_BIN assignment + install call should be UNINDENTED
    # (column 0), proving they are not inside any `if` block. The
    # 2026-05-22 hotfix replaced the silent `|| OLLAMA_BIN=""` swallow
    # with an `if ! install_rootless_ollama_binary; then ... fi` block
    # that surfaces the install-log tail on failure. See
    # test_install_sh_surfaces_ollama_install_failure_inline for the
    # detailed contract.
    assert '\nOLLAMA_BIN="$NVH_BIN/ollama"' in install_block
    assert "\nif ! install_rootless_ollama_binary; then" in install_block
    # The model pull should be unconditional (when Ollama is up), not
    # deferred to should_launch_webui.
    assert "should_launch_webui" not in install_block, (
        "regression: install.sh defers model pull to the WebUI but the WebUI "
        "launch path (`nvh workstation --launch`) doesn't pull. The deferred "
        "branch leaves users with no model."
    )
    # And the pull call itself should be present in the block.
    assert "pull_nvwizard_model_cli" in install_block

    # The capability-matrix display is still GPU-gated (correct — no GPU
    # = no per-tier capability bundle).
    assert 'if [ -n "$GPU_NAME" ]; then\n    print_capability_summary' in install


def test_nvh_workstation_launch_implies_with_local_ai() -> None:
    """`nvh workstation --launch -y` (the command install.sh invokes
    after package install) must imply --with-local-ai. Without that, the
    WebUI launches over a /setup page where Ollama still shows
    MISSING-RUNTIME — which is exactly the regression we shipped twice
    before catching it on a real rig.

    This is belt-and-suspenders for the install.sh fix: install.sh now
    installs Ollama + pulls the model BEFORE invoking workstation, but
    users who run `nvh workstation --launch` directly (without curl|bash)
    should ALSO get a working stack.
    """
    cli = (ROOT / "nvh" / "cli" / "main.py").read_text(encoding="utf-8")

    # Find the workstation command body and verify the implication.
    workstation_block = cli.split("def workstation(", 1)[1].split("\ndef ", 1)[0]
    # The implication must fire when launch=True even without all_in_one.
    assert "if launch and not with_local_ai:" in workstation_block
    assert "with_local_ai = True" in workstation_block
    # Comment explains the why so future edits know. We use the
    # hyphenated form to keep the phrase on a single source line — the
    # multi-word non-hyphenated form is hard to keep intact across line
    # wraps in the comment block.
    assert "everything-just-works-out-of-the-box" in workstation_block


def test_debug_report_probe_timeout_matches_system_console() -> None:
    """Real-rig photo 2026-05-22 (4th install retest) showed the Debug
    Report SUMMARY claiming "API process is not listening" with
    `(3002ms) error: This operation was aborted` while the SAME page's
    server-rendered service-control panel said "nvHive API READY". The
    contradiction was: the Debug Report's probeService default timeout
    was 3000ms (set when this code was written, never updated when
    SystemConsole's PROBE_TIMEOUT_MS was bumped to 8000ms in PR #81).

    Both probe surfaces must share the same tolerance, otherwise users
    will keep seeing this exact false-positive during the heavy-I/O
    window of a fresh-install model pull.
    """
    debug_route = (
        ROOT / "web" / "app" / "api" / "debug" / "report" / "route.ts"
    ).read_text(encoding="utf-8")
    console = (
        ROOT / "web" / "components" / "SystemConsole.tsx"
    ).read_text(encoding="utf-8")

    # SystemConsole already has the 8s timeout (locked in by
    # test_system_console_probe_timeout_matches_probe_interval).
    assert "PROBE_TIMEOUT_MS = 8_000" in console
    # Debug Report's probeService default must also be 8000.
    assert "async function probeService(url: string, timeoutMs = 8000)" in debug_route
    # Negative: the old 3000 default is gone.
    assert "timeoutMs = 3000" not in debug_route
    # Comment cross-references the SystemConsole + names the regression.
    assert "matches SystemConsole's PROBE_TIMEOUT_MS" in debug_route


def test_install_sh_uses_services_start_for_verified_bringup() -> None:
    """The owner-requested contract: "all services installed and verified
    up and running via CLI view. Once everything is up and running then
    launch the browser so it starts in a good and working state."

    install.sh must call `nvh services start --open` at the end (not
    `nvh workstation --launch -y`). `nvh services start` is the
    Rich-Live-progress-table command that:
      1. Brings up Ollama → API → WebUI in order
      2. Health-gates each step before the next starts
      3. Shows live per-service status (waiting → starting → healthy/failed)
      4. Opens the browser ONLY when all three services are healthy

    `workstation --launch` had no such gate — it opened the browser as
    part of `nvh webui` regardless of API engine state, which led to
    every "red API offline banner on first page load" failure mode
    photographed in this cycle.
    """
    install = (ROOT / "install.sh").read_text(encoding="utf-8")

    # Find the launcher function body.
    fn_block = install.split("launch_webui_after_install() {", 1)[1].split("\n}\n", 1)[0]

    # Positive: the new bring-up-verified call is present.
    assert '"$nvh_cmd" services start --open' in fn_block
    # The user-facing copy reflects the new contract.
    assert "Verifying all services up before opening the browser" in fn_block
    assert "browser opens ONLY" in fn_block or "browser opens only" in fn_block.lower()

    # Negative: the old foreground workstation --launch is no longer
    # the install entry. `nvh workstation` is still a valid command for
    # explicit invocation but the install no longer runs it.
    assert '"$nvh_cmd" workstation --home-dir "$NVH_HOME" --launch -y' not in fn_block
    # Failure path tells the user the retry command and doesn't deadend.
    assert "services start" in fn_block.split("Service bring-up failed", 1)[1]


def test_reconnect_hint_names_the_command_that_brings_services_back() -> None:
    """install.sh's closing block used to say "On reconnect: just type 'nvh'".
    Bare `nvh` opens the terminal REPL and starts neither the API nor the
    WebUI, so someone following the hint got a chat prompt and a browser tab
    that could not reach anything. The command that brings Ollama, the API
    and the WebUI back behind their health gates is `nvh services start
    --open`, the one the installer runs itself in launch_webui_after_install."""
    install = (ROOT / "install.sh").read_text(encoding="utf-8")
    hints = [
        line for line in install.splitlines()
        if "On reconnect" in line and line.lstrip().startswith("echo")
    ]
    assert len(hints) == 1
    assert "nvh services start --open" in hints[0]
    assert "just type" not in hints[0]

    # No installer or launcher points a returning user at bare `nvh` for this.
    for name in ("install.sh", "install.ps1", "install-mac.sh", "start-linux.sh"):
        assert "On reconnect: just type" not in (ROOT / name).read_text(encoding="utf-8")

    # The command the hint names exists, with that flag.
    cli = (ROOT / "nvh" / "cli" / "main.py").read_text(encoding="utf-8")
    assert '@services_app.command("start")' in cli
    assert '"--open/--no-open"' in cli


def test_services_start_uses_rich_live_progress_table() -> None:
    """The `nvh services start` command must show a Rich Live table with
    per-service rows that update in place (waiting → starting → healthy
    /failed). The owner asked for a "CLI view" — the table is the view.

    Each row must support all four states so an install never leaves a
    user staring at an ambiguous "starting…" forever (skipped states
    must propagate when an earlier step fails).
    """
    cli = (ROOT / "nvh" / "cli" / "main.py").read_text(encoding="utf-8")
    # Find the services_start command body.
    body = cli.split("def services_start(", 1)[1].split("\n@services_app", 1)[0]

    # Rich Live + Table imports / usage.
    assert "from rich.live import Live" in body
    assert "from rich.table import Table" in body
    assert "with Live(" in body
    assert "live.update(" in body

    # The four canonical row states.
    for status in ("waiting", "starting", "healthy", "failed", "skipped"):
        assert status in body, f"missing status: {status}"

    # Begin + complete callbacks so the row can show 'starting' mid-step.
    assert "on_step_begin" in body
    assert "_on_begin" in body

    # Browser only opens on success — the failure path raises before
    # the success-banner is printed.
    assert "All services healthy" in body
    assert "raise typer.Exit(1)" in body
    # The success message references the actual webui port, through
    # services.webui_url: 127.0.0.1 or wherever the WebUI answers. A
    # hard-coded localhost can resolve to ::1, where it does not.
    assert "home_url = webui_url(webui_port" in body
    # Escaped: a bracketed IPv6 host is otherwise read as console markup.
    assert 'dest = f"Browser → {escape(home_url)}"' in body
    assert "localhost" not in body


def test_start_pipeline_threads_on_step_begin_callback() -> None:
    """`start_pipeline` must accept + invoke an `on_step_begin` callback
    so the Rich Live table can render 'starting' state for the step
    currently being attempted. Without this, the table would jump from
    'waiting' straight to 'healthy/failed' with no visible in-progress
    state — feels like a freeze on slow rigs where each step's health
    wait can run 15-20s.
    """
    services_py = (ROOT / "nvh" / "cli" / "services.py").read_text(encoding="utf-8")

    # The signature + propagation through restart_pipeline.
    assert "on_step_begin: Any = None" in services_py
    assert "on_step_begin(\"Ollama\")" in services_py
    assert "on_step_begin(\"API\")" in services_py
    assert "on_step_begin(\"WebUI\")" in services_py
    # restart_pipeline must thread the same callback so the Live table
    # works on restart too.
    assert services_py.count("on_step_begin=on_step_begin") >= 1


def test_services_start_runs_wizard_smoke_test_before_browser() -> None:
    """The final piece of the "open the browser only on a working state"
    contract: `nvh services start` must run a real end-to-end Wizard
    smoke test as the 4th pipeline step, AFTER WebUI port is listening
    but BEFORE the browser opens.

    Why: three ports listening doesn't prove the Wizard can actually
    answer. The model might not be loaded, the engine might be in a
    broken state, providers might be misconfigured. The smoke test
    POSTs to /v1/wizard/chat and waits for a non-empty answer — the
    minimum signal that the user can chat.

    Permissive: fallback-mode answers (no local LLM available) still
    count as ok for the browser-open decision. Only timeouts / endpoint
    errors / empty answers gate the browser.
    """
    services = (ROOT / "nvh" / "cli" / "services.py").read_text(encoding="utf-8")
    cli = (ROOT / "nvh" / "cli" / "main.py").read_text(encoding="utf-8")

    # The helper exists and POSTs to the canonical Wizard endpoint.
    assert "def wizard_smoke_test(" in services
    assert "/v1/wizard/chat" in services
    # Generous default timeout — bumped 2026-05-22 from 45s to 90s
    # after audit found cold-cache first-run could exceed 45s on slow
    # ephemeral disks. The per-call timeout shape is asserted by
    # test_wizard_smoke_test_distinguishes_llm_from_deterministic_fallback.
    assert "timeout: float = 90.0" in services
    # Permissive on response shape — handles wrapped and flat envelopes.
    assert 'body.get("data") or body' in services

    # start_pipeline runs the smoke test as the 4th step, after WebUI.
    pipeline_block = services.split("def start_pipeline(", 1)[1].split(
        "\ndef restart_pipeline(", 1,
    )[0]
    assert "wizard_smoke_test(" in pipeline_block
    assert 'on_step_begin("Smoke test")' in pipeline_block
    assert 'on_step("Smoke test"' in pipeline_block
    # The smoke step must come AFTER the WebUI step in source order.
    webui_idx = pipeline_block.index('on_step_begin("WebUI")')
    smoke_idx = pipeline_block.index('on_step_begin("Smoke test")')
    assert smoke_idx > webui_idx, "smoke test must run after WebUI"

    # The Rich Live table has a 4th row for the smoke test.
    services_start_block = cli.split("def services_start(", 1)[1].split(
        "\n@services_app", 1,
    )[0]
    assert '"Smoke test"' in services_start_block
    # Skip-propagation order includes the new row.
    assert '["Ollama", "API", "WebUI", "Smoke test"]' in services_start_block


def test_services_smoke_test_subcommand_exists() -> None:
    """`nvh services smoke-test` is the standalone command users run
    when they want to verify the stack works without redoing the full
    start pipeline. Exits 0 on success, 1 on hard failure with a
    diagnostic hint pointing at `nvh status` + `nvh status --deep`
    + `nvh services restart`.
    """
    cli = (ROOT / "nvh" / "cli" / "main.py").read_text(encoding="utf-8")

    # Subcommand wiring.
    assert '@services_app.command("smoke-test")' in cli
    assert "def services_smoke_test(" in cli
    # Body imports + calls the shared helper (no duplicate logic).
    body = cli.split("def services_smoke_test(", 1)[1].split("\n@", 1)[0]
    assert "from nvh.cli.services import wizard_smoke_test" in body
    # The diagnostic hints on failure.
    assert "nvh status" in body
    assert "nvh status --deep" in body
    assert "nvh services restart" in body
    # Non-zero exit on hard failure.
    assert "raise typer.Exit(1)" in body


def test_wizard_smoke_test_distinguishes_llm_from_deterministic_fallback() -> None:
    """2026-05-22 audit (Agent B): the previous wizard_smoke_test treated
    any non-empty answer as "ok: <mode>". But the deterministic-fallback
    path in `nvh/integrations/wizard/chat.py` ALWAYS returns a non-empty
    answer (canned "open Setup" replies) — so the smoke test greened the
    gate even when no LLM was actually loaded. The fix:

      - mode == "llm"                              → (True, "ok: llm")
      - mode in {"deterministic", "deterministic-stream-fallback"}
        → (True, "degraded: <mode> (no LLM); <fallback_reason>")

    Both still return ok=True so the browser opens (the user has SOME
    Wizard, even if degraded), but the caller can detect "degraded:"
    prefix and render a yellow row instead of green.
    """
    services_py = (ROOT / "nvh" / "cli" / "services.py").read_text(encoding="utf-8")

    # Mode-based classification.
    assert 'mode == "llm"' in services_py
    assert "degraded:" in services_py
    # Surfaces fallback_reason from the response body so the user sees
    # WHY it fell back.
    assert "fallback_reason" in services_py
    # Default timeout bumped to 90s (Agent A: cold-cache first-run can
    # exceed 45s on slow ephemeral disks).
    assert "timeout: float = 90.0" in services_py


def test_start_ollama_kills_wedged_process_before_spawn() -> None:
    """2026-05-22 audit (Agent A): start_api had kill_stale_api for the
    wedged-but-listening case. start_ollama did not. Common after OOM
    on small VRAM nodes: Ollama is still bound to :11434 but /api/tags
    doesn't respond. The new spawn fails to bind, error message is the
    opaque "did not bind 11434 in 15s". Fix: mirror the kill_stale
    branch from start_api.
    """
    services_py = (ROOT / "nvh" / "cli" / "services.py").read_text(encoding="utf-8")
    # Locate the start_ollama body.
    body = services_py.split("def start_ollama(", 1)[1].split("\ndef ", 1)[0]
    # The wedged-recovery branch.
    assert "if port_listening(OLLAMA_PORT):" in body
    assert "kill_stale_port(OLLAMA_PORT)" in body


def test_start_pipeline_attaches_log_tail_to_failure_result() -> None:
    """2026-05-22 audit (Agent B): every previously-failed retest cycle
    was a user squinting at "did not become healthy in 20s" with no
    log path or content. start_pipeline now populates StartResult.log_path
    + StartResult.log_tail on every failure so the CLI can show the
    actual error inline.
    """
    services_py = (ROOT / "nvh" / "cli" / "services.py").read_text(encoding="utf-8")
    cli_py = (ROOT / "nvh" / "cli" / "main.py").read_text(encoding="utf-8")

    # Dataclass fields.
    assert "log_path: str | None = None" in services_py
    assert "log_tail: list[str] = field(default_factory=list)" in services_py
    # Helper that reads the tail.
    assert "def read_log_tail(" in services_py
    # Populated on each failure path in start_pipeline.
    pipeline_block = services_py.split("def start_pipeline(", 1)[1].split(
        "\ndef restart_pipeline(", 1,
    )[0]
    assert pipeline_block.count("result.log_path =") >= 3, \
        "expected log_path populated on Ollama/API/WebUI/Smoke-test failure"
    assert pipeline_block.count("result.log_tail = read_log_tail(") >= 3

    # CLI services_start prints the tail on failure.
    services_start_block = cli_py.split("def services_start(", 1)[1].split(
        "\n@services_app", 1,
    )[0]
    assert "result.log_path" in services_start_block
    assert "result.log_tail" in services_start_block
    assert "end tail" in services_start_block


def test_start_api_bridge_route_uses_opensync_not_filehandle() -> None:
    """2026-05-22 audit (Agent D): /api/services/start-api/route.ts used
    `await fs.open(logPath, 'a')` which returns a FileHandle with a GC
    finalizer that calls .close() on the underlying fd. Once `fh`
    becomes unreachable (immediately on function return), GC can close
    the fd BEFORE spawn() has finished duplicating it into the child,
    producing an `nvh serve` whose stdout/stderr writes to a closed fd
    → silent crash on first log line. Fix: use fs.openSync (raw int,
    no finalizer) and close the parent's reference explicitly after
    spawn dups it.
    """
    route_ts = (
        ROOT / "web" / "app" / "api" / "services" / "start-api" / "route.ts"
    ).read_text(encoding="utf-8")

    # Positive: openSync is used.
    assert "openSync(logPath, 'a')" in route_ts
    # Negative: the FileHandle-returning fs.open is gone.
    assert "await fs.open(logPath" not in route_ts
    # Parent closes its reference after spawn so the fd doesn't leak.
    assert "fsSync.closeSync(logFd)" in route_ts


def test_install_sh_bashrc_hook_uses_pgrep_guard_before_spawning_ollama() -> None:
    """2026-05-22 audit (Agent D): the .bashrc hook used only a curl
    probe to decide whether to fork `ollama serve &`. On a slow daemon
    the curl false-negatives and every new terminal during boot forks
    an additional `ollama serve` racing for :11434. With multi-tab
    terminals this stormed the OS. Fix: add a `pgrep -f "ollama serve"`
    guard so the hook is idempotent.
    """
    install = (ROOT / "install.sh").read_text(encoding="utf-8")
    # The marker strings appear twice in install.sh — once in an awk
    # skip-block on lines 241-242 (used to dedupe re-installs), and
    # once in the actual heredoc that's appended to the user's rc.
    # We want the rc-heredoc body — split on the heredoc start marker
    # ("RCEOF") to skip the awk reference.
    rc_heredoc = install.split("cat >> \"$tmp\" << RCEOF", 1)[1].split(
        "RCEOF\n", 1,
    )[0]
    # The pgrep guard.
    assert "pgrep -f" in rc_heredoc
    assert "ollama serve" in rc_heredoc


def test_nvh_services_stop_subcommand_exists_and_preserves_ollama_by_default() -> None:
    """2026-05-22 audit (Agent B, finding F4): help text + log copy
    referenced `nvh services stop` but the command was never registered.
    Users running it got typer's "No such command 'stop'" error. Fix:
    register the command. Default behavior preserves Ollama (warm model
    cache is expensive to rebuild); --ollama flag opts in to stopping
    it too.
    """
    cli_py = (ROOT / "nvh" / "cli" / "main.py").read_text(encoding="utf-8")

    # Subcommand wiring.
    assert '@services_app.command("stop")' in cli_py
    assert "def services_stop(" in cli_py
    # Body asserts the right shape.
    body = cli_py.split("def services_stop(", 1)[1].split("\n@", 1)[0]
    # Reverse-dependency order: WebUI before API.
    webui_idx = body.index("WebUI on :")
    api_idx = body.index("API on :")
    assert webui_idx < api_idx, "WebUI must stop before API (reverse dependency order)"
    # Ollama is preserved by default (only stops on --ollama flag).
    assert "preserves warmed model cache" in body
    assert '"--ollama/--no-ollama"' in body


def test_services_pipeline_preloads_ollama_default_model() -> None:
    """2026-05-22 audit (Agent B finding F2 / Agent C finding C4):
    `ollama_healthy()` returns True the instant /api/tags responds —
    well before any model weights are mmap'd into RAM. The user's
    FIRST chat turn then cold-loads the model inline (30-60s on CPU),
    feeling like a hang. Fix: fire-and-forget a `/api/generate
    {prompt:"", keep_alive:"10m"}` after start_ollama returns healthy,
    so the model is warm by the time the smoke test runs.

    Opt-out: NVH_OLLAMA_PRELOAD=0 for unit-test / scripted contexts
    that don't want a background warmup thread.
    """
    services_py = (ROOT / "nvh" / "cli" / "services.py").read_text(encoding="utf-8")

    assert "def _preload_default_model(" in services_py
    assert "_preload_default_model()" in services_py
    # The Ollama keep-alive warmup pattern.
    assert "keep_alive" in services_py
    assert "/api/generate" in services_py
    # Opt-out env knob.
    assert "NVH_OLLAMA_PRELOAD" in services_py
    # Best-effort: runs in a daemon thread so start_ollama doesn't block.
    assert "daemon=True" in services_py


def test_model_download_countdown_surfaces_size_and_skip_options() -> None:
    """2026-05-22 audit (Agent C, C1): the previous 10-second countdown
    showed only `Downloading <model> for AI Wizard in 10... press s to skip`
    with no size estimate, no time estimate, no explanation of what
    skipping means. Non-engineer users either panic-skipped or sat
    through a multi-GB pull blind.

    The new copy shows: model name + estimated size, a one-line
    description of what the model is, a TTY-mode skip prompt with
    explicit "[s] to skip" hint AND a headless-mode env-knob hint so
    piped installs aren't silently committed to a multi-GB download.
    """
    install = (ROOT / "install.sh").read_text(encoding="utf-8")

    # Size-hint helper exists and reads the size from the tier table row
    # (pick_for_tag(...).weights_gb) instead of a hand-typed case table, so
    # the countdown can never describe a different model than the pull.
    assert "nvwizard_model_size_hint()" in install
    assert "pick_for_tag" in install
    assert "weights_gb" in install
    assert "~32 GB" not in install
    assert "~7.9 GB" not in install

    # New banner copy.
    assert "AI Wizard local brain:" in install
    assert "you can grab it later from /setup" in install
    # Headless install hint surfaces the opt-out env knob inline so
    # piped installs don't ambush users with multi-GB pulls.
    assert "Headless install" in install
    assert "NVH_INSTALL_MODEL_DOWNLOAD=0 bash install.sh" in install


def test_api_health_banner_uses_brand_green_during_boot_grace() -> None:
    """2026-05-22 audit (Agent C, C2): the boot-grace banner used an
    amber palette. First-time users read banner COLOR, not text — amber
    + chip "Starting up…" reads as "something's wrong" even though the
    message says everything's fine. Brand-green during the 20s warmup
    window so the user sees "things are happening and that's expected."
    Reserve amber/red for actual degraded / down states.
    """
    banner = (ROOT / "web" / "components" / "ApiHealthBanner.tsx").read_text(encoding="utf-8")

    # The nvHive brand-green chip background (lives in the isStarting
    # branch of the palette ternary).
    assert "#76B900" in banner
    # New chip label.
    assert "'Warming up'" in banner
    # Negative: the old amber-900 palette is gone for the starting state.
    # (Amber may still appear elsewhere in the codebase but the banner
    # should now use green.)
    assert "amber-900" not in banner
    # Down state still uses red — separate branch.
    assert "'API offline'" in banner
    # Copy is reassuring, not alarming.
    assert "Warming up the AI engine" in banner
    # Negative: the old "Starting up…" chip label is gone.
    assert "'Starting up…'" not in banner


def test_services_start_table_uses_outcome_oriented_labels() -> None:
    """2026-05-22 audit (Agent C, C3): row labels were technical names
    (Ollama / API / WebUI / Smoke test). First-time users had no model
    for what those mean. New labels lead with outcome ("Local AI brain")
    + technical name parenthetical so engineers still find their bearings.
    """
    cli = (ROOT / "nvh" / "cli" / "main.py").read_text(encoding="utf-8")
    body = cli.split("def services_start(", 1)[1].split("\n@services_app", 1)[0]

    # The four outcome-oriented labels.
    assert "Local AI brain (Ollama)" in body
    assert "nvHive backend (API)" in body
    assert "Web dashboard (WebUI)" in body
    assert "End-to-end test" in body
    # Status verb softened: "ready" reads more like "you can use it"
    # than "healthy" which is engineer-speak.
    assert "✓ ready" in body


def test_system_console_compacts_when_all_services_healthy() -> None:
    """2026-05-22 audit (Agent C, C5): when all services are healthy
    the System Console shouldn't read as a permanent "tech-debt
    billboard" with three action buttons (Restart API · Doctor ·
    Logs ▾). Compact-mode shows a single green "● All systems good"
    indicator + the Logs toggle. Action buttons reappear the instant
    any chip turns red/amber.
    """
    console = (ROOT / "web" / "components" / "SystemConsole.tsx").read_text(encoding="utf-8")

    # The compact-mode derivation.
    assert "const allGreen = " in console
    assert "apiHealthy === true && ollamaHealthy === true" in console
    assert "const compact = allGreen && collapsed" in console
    # Compact-mode renders the "all systems good" indicator + hides
    # action buttons (Restart API / Doctor) until something turns red.
    assert "All systems good" in console
    # The dead `!collapsed === false` operator-precedence conditional
    # is gone (D7).
    assert "!collapsed === false" not in console


def test_install_sh_fallback_chain_uses_positive_framing() -> None:
    """2026-05-22 audit (Agent C, C6): the fallback chain printed
    "Trying fallback X (preferred Y unavailable)..." and on failure
    "Pull of Z failed (exit N)." Non-engineer users read this as "the
    install just died." Reframe as positive swap ("Switching to a
    smaller model: X (better fit for this rig)") so the chain walking
    looks like working-as-designed adaptation, not failure.
    """
    install = (ROOT / "install.sh").read_text(encoding="utf-8")

    # Positive framing.
    assert "Switching to a smaller model:" in install
    assert "better fit for this rig" in install
    # The old alarming phrasing is gone from the user-facing path.
    # (The phrase "preferred $preferred unavailable" was in the old
    # echo; the new echo uses positive framing instead.)
    assert "Trying fallback $model (preferred" not in install


def test_kill_stale_api_pkill_regex_anchors_on_port_argument() -> None:
    """2026-05-22 audit (Agent D, D6): the previous pkill -f regex was
    `"nvh serve.*<port>"` which matched any process whose cmdline
    contained "nvh serve" followed by the port number ANYWHERE,
    including `nvh serve --port 80001 --log-port 8000` which would
    falsely match a process on port 80001 when asked to kill port 8000.

    The tightened form matches only `--port <N>` or `--port=<N>` to
    avoid the false positive on multi-instance rigs.
    """
    services_py = (ROOT / "nvh" / "cli" / "services.py").read_text(encoding="utf-8")
    kill_block = services_py.split("def kill_stale_api(", 1)[1].split(
        "\ndef ", 1,
    )[0]
    # The anchored form is present.
    assert "--port[= ]" in kill_block
    # The old loose form is gone.
    assert 'nvh serve.*{port}"' not in kill_block


def test_debug_report_log_tail_is_bounded_to_64kb() -> None:
    """2026-05-22 audit (Agent D, D8): /api/debug/report previously
    called `fs.readFile(path, 'utf8')` which buffers the entire log
    into memory before slicing the tail. install.log grows unbounded
    across re-runs (tee -a, no rotation), so on a user who has re-run
    install 10 times this is a 100MB+ read per Debug Report click —
    blocks the Node event loop. The bounded read seeks to the last
    64KB and reads only that.
    """
    route = (
        ROOT / "web" / "app" / "api" / "debug" / "report" / "route.ts"
    ).read_text(encoding="utf-8")

    # The cap constant + the bounded-read code path.
    assert "LOG_TAIL_CAP_BYTES = 64 * 1024" in route
    # fs.open + read at offset for large files.
    assert "stat.size - LOG_TAIL_CAP_BYTES" in route
    assert "await fh.read(" in route
    # Drop the partial first line (we started mid-line).
    assert "may be a partial line" in route


def test_ollama_binary_lookup_checks_rootless_paths_defensively() -> None:
    """2026-05-22 real-rig regression: install.sh ran, Ollama install
    failed silently (`install_rootless_ollama_binary || OLLAMA_BIN=""`),
    install.sh continued without aborting. At the END, `nvh services
    start --open` couldn't find the binary and aborted with the
    confusing "ollama binary not found (run install.sh first)" message
    — even though install.sh HAD just run.

    The defensive fix layers _ollama_binary's resolution so even when
    the subprocess doesn't inherit PATH cleanly OR install.sh wrote to
    a slightly different path, the rootless locations are checked
    explicitly. Same shape as resolveNvhBinary in nvh-bridge.ts.
    """
    services_py = (ROOT / "nvh" / "cli" / "services.py").read_text(encoding="utf-8")
    body = services_py.split("def _ollama_binary(", 1)[1].split("\ndef ", 1)[0]

    # All four explicit lookup paths are wired.
    assert 'os.environ.get("NVH_OLLAMA_BIN")' in body
    assert 'os.environ.get("NVH_BIN")' in body
    assert 'os.environ.get("NVH_HOME")' in body
    # Default home fallback for when neither env is set.
    assert '"nvhive", "bin", "ollama"' in body
    # PATH lookup is last resort, not first.
    path_idx = body.index('shutil.which("ollama")')
    home_idx = body.index("nvhive")
    assert path_idx > home_idx, "PATH lookup must come after rootless-path checks"


def test_install_sh_surfaces_ollama_install_failure_inline() -> None:
    """2026-05-22 real-rig regression: `install_rootless_ollama_binary
    || OLLAMA_BIN=""` swallowed errors silently. install.sh would
    continue as if everything were fine, then the bring-up pipeline
    aborted at the end with a confusing message and the user had no
    idea what actually went wrong.

    The fix dumps the ollama-install.log tail inline on failure so the
    user sees the real cause (download 404, extract failure, missing
    libc, etc.) AND gets a clear "install continues but local Wizard
    won't work" warning instead of cascading into the bring-up.
    """
    install = (ROOT / "install.sh").read_text(encoding="utf-8")

    # The new failure-handling block.
    assert "if ! install_rootless_ollama_binary; then" in install
    assert "Ollama binary install failed." in install
    # Dumps the install log tail inline for diagnosis.
    assert 'tail -n 20 "$NVH_LOGS/ollama-install.log"' in install
    # Tells the user install.sh continues but local Wizard won't work.
    assert "API + WebUI can still come up on cloud providers" in install
    assert "local Wizard won't work" in install


def test_start_ollama_error_points_at_install_log() -> None:
    """The "binary not found" error message must point at
    $NVH_HOME/logs/ollama-install.log so users can see what install.sh
    actually did. The previous message ("run install.sh first") was
    confusing on a rig where install.sh JUST ran but failed silently.
    """
    services_py = (ROOT / "nvh" / "cli" / "services.py").read_text(encoding="utf-8")
    # Locate the binary-not-found error return.
    body = services_py.split("def start_ollama(", 1)[1].split("\ndef ", 1)[0]
    assert "ollama binary not found at $NVH_HOME/bin/ollama" in body
    assert "ollama-install.log" in body
    # The previous flat "run install.sh first" message is gone.
    assert '"ollama binary not found (run install.sh first)"' not in body


def test_nvh_init_suppresses_litellm_noise() -> None:
    """2026-05-22 real-rig: users saw "common_utils.py:24 No module named
    botocore" and similar errors scrolling past during install.sh.
    Source: litellm's bedrock/sagemaker plugins try `import boto3` at
    module load — soft-failures litellm catches, but the logging happens
    before nvh.cli.main:main()'s suppression runs.

    Move the suppression to nvh/__init__.py so it fires the moment any
    nvh code is imported, including module-level `import litellm` in
    provider files that run before main().
    """
    init_py = (ROOT / "nvh" / "__init__.py").read_text(encoding="utf-8")
    assert "_suppress_litellm_noise" in init_py
    # Calls the function eagerly at module load.
    assert "_suppress_litellm_noise()" in init_py
    # Sets the litellm-side flag.
    assert "litellm.suppress_debug_info = True" in init_py
    # Quiets the package-level bedrock/sagemaker loggers explicitly so
    # boto3-import-failure tracebacks don't surface during install.
    assert 'logging.getLogger("LiteLLM").setLevel' in init_py
    assert "litellm.llms.bedrock" in init_py
    assert "litellm.llms.sagemaker" in init_py


def test_install_sh_extract_heredoc_uses_correct_studio_packs_path() -> None:
    """2026-05-22 real-rig regression — THE smoking gun behind all the
    failed installs in this cycle.

    install.sh's Python heredoc imports `_extract_ollama_archive` to
    unpack the downloaded Ollama tarball. The module lives at
    `nvh.integrations.installs.studio_packs` (note the `.installs.`
    middle segment). install.sh previously imported
    `nvh.integrations.studio_packs` — silently raising
    ModuleNotFoundError, which install.sh logged as "Ollama
    extraction failed" and continued without an extracted binary.

    Bring-up then aborted at the very end with the confusing "ollama
    binary not found (run install.sh first)" message — on a rig
    where install.sh HAD just run. Single line, broke every install
    until 2026-05-22.

    The contract test asserts the heredoc uses the CORRECT canonical
    module path AND that the wrong path is gone, so this can't
    silently regress.
    """
    install = (ROOT / "install.sh").read_text(encoding="utf-8")

    # Correct path — every other importer in the codebase uses this
    # one (see grep nvh/ --include='*.py').
    assert "from nvh.integrations.installs.studio_packs import _extract_ollama_archive" in install
    # Negative: the wrong path that caused the regression is gone.
    # We anchor with the import statement to avoid matching narrative
    # comment text that may reference the historical bug.
    assert "from nvh.integrations.studio_packs import" not in install


def test_webui_version_matches_package() -> None:
    """The WebUI top bar renders NVHIVE_VERSION from web/lib/version.ts.
    Found during the v0.40.0 release prep showing 0.35.1 while the
    package was at 0.39.0 — five releases of user-visible drift, because
    nothing bound the two. This does. (The release workflow's tag-parity
    gate covers pyproject + nvh.__version__; this extends the invariant
    to the WebUI.)
    """
    import re

    init_text = (ROOT / "nvh" / "__init__.py").read_text(encoding="utf-8")
    pkg_version = init_text.split('__version__ = "', 1)[1].split('"', 1)[0]
    ts_text = (ROOT / "web" / "lib" / "version.ts").read_text(encoding="utf-8")
    match = re.search(r"NVHIVE_VERSION = '([^']+)'", ts_text)
    assert match, "web/lib/version.ts must define NVHIVE_VERSION"
    assert match.group(1) == pkg_version, (
        f"WebUI shows v{match.group(1)} but the package is {pkg_version} — "
        "bump web/lib/version.ts in the same commit as the version bump"
    )
