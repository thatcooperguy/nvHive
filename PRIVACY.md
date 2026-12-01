# NVHive — Privacy Policy

**Effective Date:** 2026-03-31
**Version:** 1.1
**Last updated:** 2026-11-30 (factual corrections: what leaves the device, NVIDIA, storage paths)

## Summary

NVHive is a local-first tool. We don't run servers, don't collect telemetry, and don't see your data. A query answered by a cloud model goes directly from your device to that provider — we're not in the middle. The table under "What Leaves Your Device" lists every case, including the keyless free tier that is on by default.

## What NVHive Stores (on YOUR device only)

Paths are under `$NVH_HOME` (default `~/.nvh`). Versions before 0.44 kept
data in `~/.hive/`; 0.44 and later copy it into `$NVH_HOME` once and do not
read the old place again.

| Data | Location | Purpose |
|---|---|---|
| Config | `$NVH_HOME/config/config.yaml` | Your settings and preferences |
| API keys | `$NVH_HOME/config/.env` (OS keychain when `NVH_USE_KEYRING=1`) | Authenticate with AI providers |
| Conversations | `$NVH_HOME/state/nvhive.db` | Chat history (local SQLite) |
| Memory | `$NVH_HOME/vault/Wizard Memory/` | Persistent context across sessions, as plain Markdown notes in the vault |
| Knowledge base | `$NVH_HOME/rag/` | Ingested documents for RAG |
| Model weights | `$NVH_HOME/models/` | Local AI models (Nemotron, etc.) |

**All data stays on your device.** NVHive has no server, no cloud backend, no analytics endpoint.

## What Leaves Your Device

| When | What is sent | Where | Your control |
|---|---|---|---|
| A cloud model answers | The prompt: your message, the earlier turns of that conversation, and the context the Wizard adds (see below) | A provider you added a key for; or, when no local model and no keyed provider can answer, **LLM7** (`api.llm7.io`), the keyless free tier that is enabled by default | `nvh ask --local` keeps a query on the machine; set `enabled: false` on the `llm7` entry in `$NVH_HOME/config/config.yaml` to remove the keyless tier |
| An image attached in chat | The image and your question | The local vision model first; a cloud vision model (OpenAI, Google or Anthropic) only if you have that provider's key and the local path cannot answer | No cloud key, no upload |
| Hold-to-talk dictation | The recorded clip | Groq (Whisper), only when the local speech model is not installed and a Groq key is configured; the line under the mic names the path before you press it | Install the `voice` extra for local speech-to-text |
| Image generation | Your image prompt | NVIDIA's hosted image endpoint when an NVIDIA key is set; otherwise the local ComfyUI | The confirmation card names the backend before anything runs |
| Tools you connect | What each tool call carries (a Home Assistant service call, the arguments of an MCP tool) | The Home Assistant or MCP server you configured | A call that changes something asks first; an MCP tool runs unattended only if you listed it under that server's `auto_approve` |
| Provider signup | Your email | The provider's signup page | You enter it directly on their site |
| Web search | Search query | DuckDuckGo by default; SearXNG or Brave if you configure one | Configurable backend |
| URL fetch | The URL | The target website | Only when you explicitly request it |
| Model install | The model name | Ollama's registry (Hugging Face for the speech model) | Only when you install a model |
| `nvh update` | Git pull request | GitHub | Only when you run update |

**What the Wizard adds to a prompt.** To answer about your machine the Wizard
puts facts about it in the prompt: GPU and driver, operating system, the
storage paths nvHive uses, installed models, enabled providers, recent job
results and, when it searches your vault or ingested documents, the passages
it found. With a local model none of this leaves the machine. When a Wizard
turn is answered by a cloud provider, that context is sent with it.

## What NEVER Leaves Your Device

- Your API keys (stored locally, sent only to the respective provider)
- Your conversation history as a whole (the earlier turns of the conversation you are in are part of the prompt, as above)
- Your memory/preferences
- Your knowledge base documents
- Your configuration
- Any data processed in local-only mode (`nvh ask --local`)

## Local-Only Mode

`nvh ask --local "your question"` guarantees:
- Query processed by local Ollama model only
- Zero network requests made
- No logging, no caching, no persistence
- Nothing leaves your machine

## Third-Party AI Providers

When you use a cloud AI provider through NVHive:
- Your prompts are sent directly to that provider's API
- The provider's own privacy policy governs how they handle your data
- Some providers may use your data for model training (check their policies)
- NVHive stores your prompts only locally (history, cache); the Wizard adds the context described under "What Leaves Your Device" to what it sends

### Provider Privacy Policies
- OpenAI: https://openai.com/privacy
- Anthropic: https://www.anthropic.com/privacy
- Google: https://policies.google.com/privacy
- Groq: https://groq.com/privacy-policy
- Others: Check each provider's website

## NVIDIA

- NVHive uses NVIDIA's NVML library for GPU detection (local only)
- Nemotron models are downloaded from Ollama's registry and run locally
- GPU diagnostic data (`nvh status --report --nvidia-report`) stays on your device unless you choose to share it
- NVHive sends nothing to NVIDIA unless you add an NVIDIA API key. With one, NVIDIA is a cloud provider like the others: prompts routed to NVIDIA-hosted models, and image prompts when hosted image generation is used, go to NVIDIA's API

## Children

NVHive is a developer tool intended for users aged 13+. We do not knowingly collect information from children under 13.

## Your Rights

Since all data is stored locally on your device:
- **Access**: Read your data under `$NVH_HOME`
- **Delete**: `rm -rf "$NVH_HOME"` removes everything (an install that predates 0.44 may also have left `~/.hive`)
- **Portability**: Copy `$NVH_HOME` to another machine
- **Control**: You choose which providers to use and what data to share

## Opt-In Install Telemetry

NVHive ships an **opt-in, local-only** install-health logger
(`nvh.telemetry`). It is **off by default** and **never makes network
requests**.

When enabled (via `NVH_TELEMETRY=1` or `nvh.telemetry.set_enabled(True)`),
three events get appended to `$NVH_HOME/telemetry/events.jsonl`:

| Event | When it fires | Properties recorded |
|---|---|---|
| `install_completed` | First successful `nvh init` / setup wizard | platform, nvh version |
| `first_wizard_turn` | First successful end-to-end Wizard reply | provider, model, duration (ms) |
| `reconnect_survived` | Workspace resumed after a disconnect | duration since disconnect (ms) |

Every event includes a stable anonymous `install_id` (UUID4, generated
once on first emit and cached at `$NVH_HOME/telemetry/install_id`) plus
the running nvHive version.

**What is never recorded** — and is dropped by the redaction filter even
if a caller tries to pass it:

- Prompts, completions, conversation text
- API keys, bearer tokens, passwords
- File contents, file paths beyond `$NVH_HOME`
- Personally identifying information

**Reading and deleting your telemetry:**

```bash
# show the current state
cat $NVH_HOME/telemetry/events.jsonl

# disable and wipe (there is no `nvh telemetry` command)
unset NVH_TELEMETRY
rm -rf "$NVH_HOME/telemetry"
```

The bundle produced by `nvh status --report --live` includes a *summary* of the
telemetry log (event counts only — no individual records). You choose
whether to share the bundle.

With the MCP SDK 2.x line that the optional `nvhive[mcp]` extra resolves today
(mcp 1.x does not require it), and with recent FastAPI releases in the `serve`
extra, `opentelemetry-api` arrives as an API-only package: nvHive installs no
OpenTelemetry SDK and no exporter, configures none, and the package on its own
records nothing and sends nothing, so there is no telemetry egress.

## Changes

This policy may be updated. Check the repository for the latest version.

---

**NOTE: This document is a template. Consult qualified legal counsel for your jurisdiction before commercial deployment.**
