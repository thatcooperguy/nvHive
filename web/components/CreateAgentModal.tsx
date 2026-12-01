'use client';

/**
 * CreateAgentModal — wizard-style form to author a new agent profile and
 * give it a portrait. Round-trips through:
 *   POST   /v1/wizard/profiles                          (persist)
 *   POST   /v1/wizard/profiles/{name}/avatar/upload     (user-uploaded image)
 *   POST   /v1/wizard/profiles/{name}/avatar/generate   (NVIDIA-hosted or
 *                                                       local ComfyUI; falls
 *                                                       back to "upload your
 *                                                       own" when neither is
 *                                                       wired)
 *
 * Order matters for the portrait: the generate route draws for a profile
 * that is already on disk (404 otherwise), so Generate Portrait saves the
 * agent first and then asks for the image. After that the name is fixed and
 * closing the modal still reports the agent to the caller.
 *
 * Kept intentionally simple: title + description + persona prompt + a couple
 * of LLM knobs (provider/model/temperature) + portrait. Power users can edit
 * the YAML directly under NVH_HOME/agent-profiles/.
 */

import { useEffect, useRef, useState } from 'react';
import AgentAvatar from '@/components/AgentAvatar';
import { portraitRefusal } from '@/lib/agentPortrait';
import {
  getApiAuthHeaders,
  listAgentProfiles,
  profileAvatarUrl,
  saveAgentProfile,
  uploadAgentAvatar,
  type AgentProfileSchema,
} from '@/lib/api';

/**
 * What the portrait button says when the API could not render one and sent
 * no words of its own. Since 0.46 the generate envelope names the `backend`
 * it tried (`nvidia` / `comfyui`) and carries the planner's `plan`, whose
 * `summary` is the one-line verdict — both are appended when present so the
 * user can tell "no key" from "ComfyUI is down".
 */
const AVATAR_GENERATE_FALLBACK =
  'Image generation isn’t configured (no NVIDIA API key, no local ComfyUI). Upload an image instead.';

/** The generate route's answer: the `data` envelope when it drew or declined,
 * FastAPI's bare `detail` when it refused the request (401, 404). */
interface GenerateData {
  ok?: boolean;
  error?: unknown;
  hint?: unknown;
  backend?: unknown;
  plan?: string | { summary?: unknown } | null;
}

interface GenerateResponse {
  data?: GenerateData;
  detail?: unknown;
}

interface Props {
  open: boolean;
  onClose: () => void;
  onCreated?: (name: string) => void;
  /** Tool names from the live /v1/wizard/tools catalog (WizardThread already
   * fetches it). When provided and non-empty these are the options; the
   * static list below is only the fallback for hosts without the catalog. */
  toolNames?: string[];
}

/** Fallback whitelist options — keep in sync with the shipped registry
 * (nvh/integrations/wizard/tools.py + home_assistant.py). Prefer passing
 * `toolNames` from the catalog so a new tool never needs a UI edit. */
const TOOL_OPTIONS = [
  'diagnose',
  'refresh_models',
  'repair_workspace',
  'validate_provider_key',
  'save_provider_key',
  'rag_ask',
  'rag_ingest',
  'rag_ask_vault',
  'web_search',
  'home_assistant_status',
  'home_assistant_entities',
  'home_assistant_state',
  'home_assistant_services',
  'home_assistant_call',
  // Device settings (proposal §3.4). The first two are read-only / dry-run;
  // the rest are the privileged (sudo) tier — whitelisting one here still
  // leaves it gated by the red approval card and by NVH_ALLOW_PRIVILEGED.
  'system_settings_get',
  'system_settings_plan',
  'system_settings_apply',
  'apt_install',
  'snap_install',
  'service_enable',
  // Spark playbooks (proposal §3.5). `playbook_list` / `playbook_plan` are
  // read-only (catalogue + compiled plan); `playbook_install` is privileged
  // and runs only behind the red approval card.
  'playbook_list',
  'playbook_plan',
  'playbook_install',
];

export default function CreateAgentModal({ open, onClose, onCreated, toolNames }: Props) {
  const toolOptions = toolNames && toolNames.length > 0 ? toolNames : TOOL_OPTIONS;
  const [name, setName] = useState('');
  const [title, setTitle] = useState('');
  const [description, setDescription] = useState('');
  const [systemPrompt, setSystemPrompt] = useState('');
  const [provider, setProvider] = useState('');
  const [model, setModel] = useState('');
  const [temperature, setTemperature] = useState<string>('');
  const [toolsAllowed, setToolsAllowed] = useState<Set<string>>(new Set());
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [avatarPreview, setAvatarPreview] = useState<string | null>(null);
  const [generating, setGenerating] = useState(false);
  // The name this modal has already saved. Generate Portrait saves the agent
  // before it draws (see handleGenerate), so from then on the agent exists
  // whether or not Save Agent is pressed.
  const [savedSlug, setSavedSlug] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  // Declared before the early return below so hook order is stable.
  const pendingUpload = useRef<File | null>(null);

  useEffect(() => {
    if (!open) return;
    setName('');
    setTitle('');
    setDescription('');
    setSystemPrompt('');
    setProvider('');
    setModel('');
    setTemperature('');
    setToolsAllowed(new Set());
    setError(null);
    setAvatarPreview(null);
    setSavedSlug(null);
    // The ref outlives a close: without this the image picked for the last
    // agent would be uploaded as the next one's portrait.
    pendingUpload.current = null;
  }, [open]);

  if (!open) return null;

  const slug = name.trim().toLowerCase().replace(/[^a-z0-9-]+/g, '-').replace(/^-+|-+$/g, '');
  const canSave = slug.length > 0 && title.trim().length > 0 && systemPrompt.trim().length > 0;

  // Every way out that is not Save Agent. An agent Generate Portrait already
  // saved is reported to the caller here, so its list shows what is on disk.
  const close = () => {
    if (savedSlug) onCreated?.(savedSlug);
    onClose();
  };

  const profilePayload = () => {
    const tools = toolsAllowed.size > 0 ? Array.from(toolsAllowed) : null;
    const temp = temperature ? Number.parseFloat(temperature) : null;
    return {
      name: slug,
      title: title.trim(),
      description: description.trim(),
      system_prompt: systemPrompt.trim(),
      provider: provider.trim(),
      model: model.trim(),
      temperature: Number.isFinite(temp) ? (temp as number) : null,
      max_tokens: null,
      tools_allowed: tools,
      tags: [],
    };
  };

  const pickFile = () => fileInputRef.current?.click();

  const onFile = async (file: File) => {
    if (!slug) {
      setError('Pick a name first so we know where to save the avatar.');
      return;
    }
    setError(null);
    try {
      // Local preview is instant; the server upload happens at save time so
      // we don't litter NVH_HOME with abandoned avatars.
      const reader = new FileReader();
      reader.onload = () => setAvatarPreview(typeof reader.result === 'string' ? reader.result : null);
      reader.readAsDataURL(file);
      // Stash the file on the ref for save-time upload.
      pendingUpload.current = file;
    } catch (err) {
      setError(err instanceof Error ? err.message : 'preview failed');
    }
  };


  const handleGenerate = async () => {
    if (!slug) {
      setError('Pick a name first so the portrait can be saved against it.');
      return;
    }
    if (!canSave) {
      setError(
        'Fill in the display title and the persona first. A portrait is drawn for a saved agent, so Generate Portrait saves this one before it draws.',
      );
      return;
    }
    setGenerating(true);
    setError(null);
    try {
      // The generate route draws for a profile that is on disk and answers
      // 404 for any other name, so the agent is saved first. A new agent
      // could never get a portrait while this ran the other way round.
      await saveAgentProfile(profilePayload());
      setSavedSlug(slug);
      const res = await fetch(
        `${getApiBaseLocal()}/v1/wizard/profiles/${encodeURIComponent(slug)}/avatar/generate`,
        {
          method: 'POST',
          // The route sits behind require_auth like the rest of the API and
          // lib/api.ts has no helper for it, so its headers are sent here.
          headers: { 'Content-Type': 'application/json', ...getApiAuthHeaders() },
          body: JSON.stringify({
            name: slug,
            prompt: description ? `Portrait avatar of an AI agent. ${description}. plain studio background, soft lighting, head-and-shoulders framing, no text.` : null,
            style: 'portrait',
          }),
        },
      );
      // A refusal is FastAPI's `{detail}` (401, 404) or, from a proxy, not
      // JSON at all; only a drawn-or-not answer carries the `data` envelope.
      const env: GenerateResponse | null = await res.json().catch(() => null);
      const data: GenerateData = env?.data ?? {};
      if (res.ok && data.ok) {
        // The portrait on disk is now the drawn one: a file picked earlier
        // must not replace it at save.
        pendingUpload.current = null;
        // Bust the cache so the avatar reload picks up the new image.
        setAvatarPreview(`/v1/wizard/profiles/${slug}/avatar?t=${Date.now()}`);
      } else {
        // The avatar route sends `plan` as the planner's summary STRING
        // (server.py `plan_summary`); an object with `summary` is tolerated.
        const rawPlan: unknown = typeof data.plan === 'string' ? data.plan : data.plan?.summary;
        // The server's own reason, not one fixed sentence: a missing key, a
        // missing profile, no image backend and a failed backend read apart.
        setError(
          portraitRefusal(
            {
              status: res.status,
              detail: env?.detail,
              error: data.error,
              hint: data.hint,
              backend: data.backend,
              plan: rawPlan,
            },
            { name: slug, fallback: AVATAR_GENERATE_FALLBACK },
          ).message,
        );
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'generate failed');
    } finally {
      setGenerating(false);
    }
  };

  const handleSave = async () => {
    if (!canSave) return;
    setSaving(true);
    setError(null);
    try {
      await saveAgentProfile(profilePayload());
      if (pendingUpload.current) {
        await uploadAgentAvatar(slug, pendingUpload.current);
      }
      onCreated?.(slug);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'save failed');
    } finally {
      setSaving(false);
    }
  };

  const previewProfile = {
    name: slug || 'new',
    title: title || 'New Agent',
    description,
    system_prompt: systemPrompt,
    provider, model,
    temperature: null, max_tokens: null,
    tools_allowed: null,
    built_in: false, tags: [],
    avatar: avatarPreview ?? '',
  } as AgentProfileSchema;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ background: 'rgba(0,0,0,0.5)' }}
      onClick={(e) => { if (e.target === e.currentTarget) close(); }}
    >
      <div
        className="w-full max-w-2xl rounded-lg border shadow-xl"
        style={{ background: 'var(--bg-card)', borderColor: 'var(--border)' }}
      >
        <div className="flex items-center justify-between border-b px-4 py-3" style={{ borderColor: 'var(--border)' }}>
          <div className="text-sm font-mono font-bold uppercase tracking-[0.18em]" style={{ color: '#76B900' }}>
            Create Agent
          </div>
          <button
            type="button"
            onClick={close}
            className="text-sm font-mono"
            style={{ color: 'var(--text-muted)' }}
          >
            ✕
          </button>
        </div>

        <div className="flex flex-col gap-4 p-4 sm:flex-row">
          {/* Avatar pane */}
          <div className="flex w-full flex-col items-center gap-2 sm:w-40">
            {/* Keyed on the preview: AgentAvatar remembers a failed load, and a
                newly drawn portrait must get a fresh try. */}
            <AgentAvatar key={avatarPreview ?? 'none'} profile={previewProfile} size="lg" />
            <button
              type="button"
              onClick={handleGenerate}
              disabled={generating || saving || !slug}
              title="Saves the agent first: a portrait is drawn for a saved agent."
              className="btn-primary w-full px-2 py-1 text-[10px] font-mono disabled:opacity-50"
            >
              {generating ? 'Generating…' : 'Generate Portrait'}
            </button>
            <button
              type="button"
              onClick={pickFile}
              disabled={!slug}
              className="btn-secondary w-full px-2 py-1 text-[10px] font-mono disabled:opacity-50"
            >
              Upload Image
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/png,image/jpeg,image/webp,image/svg+xml"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void onFile(f);
              }}
            />
          </div>

          {/* Form pane */}
          <div className="flex flex-1 flex-col gap-2">
            <label className="flex flex-col gap-1 text-[10px] font-mono" style={{ color: 'var(--text-muted)' }}>
              Agent name (used as id)
              <input
                value={name}
                onChange={(e) => setName(e.target.value)}
                // Once Generate Portrait has saved the agent, a new name would
                // leave that one behind with the portrait attached to it.
                readOnly={savedSlug !== null}
                placeholder="e.g. my-helper"
                className="rounded-sm border px-2 py-1 text-xs font-mono"
                style={{ background: 'var(--bg-card)', borderColor: 'var(--border)', color: 'var(--text-primary)' }}
              />
              {savedSlug ? (
                <span style={{ color: 'var(--text-faint)' }}>
                  Saved as <span className="text-[#76B900]">{savedSlug}</span> for the portrait, so the name is
                  fixed now. Save Agent keeps your other edits.
                </span>
              ) : name && slug !== name && (
                <span style={{ color: 'var(--text-faint)' }}>Saved as: <span className="text-[#76B900]">{slug}</span></span>
              )}
            </label>

            <label className="flex flex-col gap-1 text-[10px] font-mono" style={{ color: 'var(--text-muted)' }}>
              Display title
              <input
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="My Helper"
                className="rounded-sm border px-2 py-1 text-xs font-mono"
                style={{ background: 'var(--bg-card)', borderColor: 'var(--border)', color: 'var(--text-primary)' }}
              />
            </label>

            <label className="flex flex-col gap-1 text-[10px] font-mono" style={{ color: 'var(--text-muted)' }}>
              One-line description
              <input
                value={description}
                onChange={(e) => setDescription(e.target.value)}
                placeholder="What this agent is good at."
                className="rounded-sm border px-2 py-1 text-xs font-mono"
                style={{ background: 'var(--bg-card)', borderColor: 'var(--border)', color: 'var(--text-primary)' }}
              />
            </label>

            <label className="flex flex-col gap-1 text-[10px] font-mono" style={{ color: 'var(--text-muted)' }}>
              Persona / system prompt
              <textarea
                value={systemPrompt}
                onChange={(e) => setSystemPrompt(e.target.value)}
                rows={4}
                placeholder="You are…"
                className="resize-none rounded-sm border px-2 py-1 text-xs font-mono"
                style={{ background: 'var(--bg-card)', borderColor: 'var(--border)', color: 'var(--text-primary)' }}
              />
            </label>

            <div className="grid grid-cols-3 gap-2">
              <label className="flex flex-col gap-1 text-[10px] font-mono" style={{ color: 'var(--text-muted)' }}>
                Provider
                <input
                  value={provider}
                  onChange={(e) => setProvider(e.target.value)}
                  placeholder="ollama"
                  className="rounded-sm border px-2 py-1 text-xs font-mono"
                  style={{ background: 'var(--bg-card)', borderColor: 'var(--border)', color: 'var(--text-primary)' }}
                />
              </label>
              <label className="flex flex-col gap-1 text-[10px] font-mono" style={{ color: 'var(--text-muted)' }}>
                Model
                <input
                  value={model}
                  onChange={(e) => setModel(e.target.value)}
                  placeholder="ollama/qwen2.5:7b"
                  className="rounded-sm border px-2 py-1 text-xs font-mono"
                  style={{ background: 'var(--bg-card)', borderColor: 'var(--border)', color: 'var(--text-primary)' }}
                />
              </label>
              <label className="flex flex-col gap-1 text-[10px] font-mono" style={{ color: 'var(--text-muted)' }}>
                Temperature
                <input
                  value={temperature}
                  onChange={(e) => setTemperature(e.target.value)}
                  placeholder="0.4"
                  className="rounded-sm border px-2 py-1 text-xs font-mono"
                  style={{ background: 'var(--bg-card)', borderColor: 'var(--border)', color: 'var(--text-primary)' }}
                />
              </label>
            </div>

            <div className="text-[10px] font-mono" style={{ color: 'var(--text-muted)' }}>
              Allowed tools (none = all)
              <div className="mt-1 flex flex-wrap gap-1">
                {toolOptions.map(name => {
                  const active = toolsAllowed.has(name);
                  return (
                    <button
                      key={name}
                      type="button"
                      onClick={() => setToolsAllowed(prev => {
                        const next = new Set(prev);
                        if (next.has(name)) next.delete(name); else next.add(name);
                        return next;
                      })}
                      className="rounded-sm border px-1.5 py-0.5 text-[9px] font-mono"
                      style={{
                        background: active ? '#76B900' : 'var(--bg-subtle)',
                        color: active ? '#ffffff' : 'var(--text-secondary)',
                        borderColor: active ? '#76B900' : 'var(--border)',
                      }}
                    >
                      {name}
                    </button>
                  );
                })}
              </div>
            </div>

            {error && (
              <div className="rounded-sm border px-2 py-1 text-[10px] font-mono" style={{ borderColor: '#dc2626', background: 'rgba(220,38,38,0.08)', color: '#dc2626' }}>
                {error}
              </div>
            )}

            <div className="mt-2 flex gap-2">
              <button
                type="button"
                onClick={handleSave}
                disabled={!canSave || saving || generating}
                className="btn-primary px-3 py-1.5 text-xs font-mono disabled:opacity-50"
              >
                {saving ? 'Saving…' : 'Save Agent'}
              </button>
              <button
                type="button"
                onClick={close}
                className="btn-secondary px-3 py-1.5 text-xs font-mono"
              >
                {/* Nothing is left to cancel once the agent is on disk. */}
                {savedSlug ? 'Close' : 'Cancel'}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function getApiBaseLocal(): string {
  // The modal posts directly because it composes form-data with a JSON body
  // and an optional file upload, both of which the wrapper helpers handle
  // separately. We mirror the wrapper's base-selection.
  if (typeof window === 'undefined') return '';
  const runtime = (window as unknown as { __HIVE_API_URL__?: string }).__HIVE_API_URL__;
  if (runtime) return runtime.replace(/\/+$/, '');
  return '';
}
