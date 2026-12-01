// The model list behind Ask's picker and the chat home's hero (app/page.tsx),
// and which model is selected while the person has not chosen one.
//
// Three calls feed the list and none of them is the whole truth:
//
//   GET /v1/models          the capability catalog: cloud rows, plus the
//                           Ollama rows the catalog happens to know
//   GET /v1/studio/models   the bundled local catalog, each row flagged
//                           `installed`
//   GET /v1/ollama/models   what Ollama has on disk right now
//
// A model pulled by hand (`ollama pull gemma4:e4b`) is in the third list
// only. Built from the first two, the picker never showed it, the hero read
// "Installed local models 0" and offered an install, and Ask defaulted to a
// cloud model that had no key. So what Ollama reports is installed whether or
// not a catalog names it, and embedding models are left out because they
// cannot chat. No DOM, no React, no `@/lib/api`: the page passes the rows in.

export interface ModelOption {
  model_id: string;
  provider: string;
  display_name: string;
  is_local?: boolean;
  /** Local and known to be on disk: Ollama listed it, or the bundled catalog
   * flags it. A catalog row for a local model nobody confirmed is not. */
  installed?: boolean;
  cost_tier?: 'free' | 'low' | 'high';
  supports_vision?: boolean;
}

/** A `GET /v1/models` row — the fields the picker reads. */
export interface CatalogModelRow {
  model_id: string;
  provider: string;
  display_name: string;
  input_cost_per_1m_tokens?: string | null;
  supports_vision?: boolean;
}

/** A `GET /v1/studio/models` row. */
export interface StudioModelRow {
  install_target: string;
  title?: string;
  installed?: boolean;
}

/** A `GET /v1/ollama/models` row. */
export interface InstalledModelRow {
  name: string;
  details?: Record<string, unknown>;
}

/** A `GET /v1/advisors` row. */
export interface ProviderState {
  name: string;
  healthy: boolean;
}

export interface ModelSources {
  catalog?: readonly CatalogModelRow[];
  studio?: readonly StudioModelRow[];
  installed?: readonly InstalledModelRow[];
}

const OLLAMA = 'ollama';
const VISION_TAG = /vision|llava|minicpm|moondream|bakllava/i;

function isLocalProvider(provider: string): boolean {
  return provider === OLLAMA || provider === 'local';
}

/** One spelling per local model: `ollama/gemma3:4b` and `gemma3:4b` are the
 * same model, and so are `moondream` and `moondream:latest`. */
export function localModelKey(id: string): string {
  return id.trim().toLowerCase().replace(/^ollama\//, '').replace(/:latest$/, '');
}

/**
 * True for a model that embeds text and cannot chat: its name says so
 * (`nomic-embed-text`, `mxbai-embed-large`) or Ollama files it under a BERT
 * family (`bge-m3`, `all-minilm`), which is how it lists every embedder.
 */
export function isEmbeddingModel(name: string, details?: Record<string, unknown>): boolean {
  if (/embed/i.test(name)) return true;
  const listed = details?.families;
  const families: unknown[] = Array.isArray(listed) ? listed : [];
  return [details?.family, ...families].some(f => typeof f === 'string' && /bert/i.test(f));
}

/** The installed Ollama models a person can chat with, in Ollama's order. */
export function installedChatModels<T extends InstalledModelRow>(installed: readonly T[]): T[] {
  return installed.filter(
    m => typeof m.name === 'string' && m.name.trim() !== '' && !isEmbeddingModel(m.name, m.details),
  );
}

/**
 * The picker's list: installed local models first (what Ollama has, then
 * what the bundled catalog flags), then the catalog's own rows. A local model
 * appears once however many sources name it and takes its readable name from
 * a catalog when one knows it; embedding models never appear.
 */
export function mergeModelOptions(sources: ModelSources): ModelOption[] {
  const catalog = sources.catalog ?? [];
  const studio = sources.studio ?? [];

  // What the catalogs know about a local model, by its one spelling.
  const titles = new Map<string, string>();
  const vision = new Map<string, boolean>();
  for (const row of catalog) {
    if (!isLocalProvider(row.provider)) continue;
    const key = localModelKey(row.model_id);
    if (row.display_name) titles.set(key, row.display_name);
    if (row.supports_vision !== undefined) vision.set(key, Boolean(row.supports_vision));
  }
  for (const row of studio) {
    if (row.title) titles.set(localModelKey(row.install_target), row.title);
  }

  const local = new Map<string, ModelOption>();
  const addLocal = (modelId: string, provider: string, installed: boolean) => {
    const key = localModelKey(modelId);
    if (!key || local.has(key)) return;
    local.set(key, {
      model_id: modelId,
      provider,
      display_name: titles.get(key) ?? modelId,
      is_local: true,
      installed,
      cost_tier: 'free',
      supports_vision: vision.get(key) ?? VISION_TAG.test(modelId),
    });
  };
  for (const row of installedChatModels(sources.installed ?? [])) addLocal(row.name.trim(), OLLAMA, true);
  for (const row of studio) {
    if (row.installed && !isEmbeddingModel(row.install_target)) addLocal(row.install_target, OLLAMA, true);
  }
  for (const row of catalog) {
    if (isLocalProvider(row.provider) && !isEmbeddingModel(row.model_id)) addLocal(row.model_id, row.provider, false);
  }

  const cloud: ModelOption[] = catalog
    .filter(row => !isLocalProvider(row.provider))
    .map(row => ({
      model_id: row.model_id,
      provider: row.provider,
      display_name: row.display_name,
      is_local: false,
      cost_tier: row.input_cost_per_1m_tokens
        ? (parseFloat(row.input_cost_per_1m_tokens) > 1 ? 'high' as const : 'low' as const)
        : 'free' as const,
      supports_vision: Boolean(row.supports_vision),
    }));

  // The picker's value is the model id alone, so an id is listed once; the
  // local model comes first and wins.
  const seen = new Set<string>();
  return [...local.values(), ...cloud].filter(model => {
    if (seen.has(model.model_id)) return false;
    seen.add(model.model_id);
    return true;
  });
}

/** How many local models are on disk — the hero's count, from the same list. */
export function installedLocalCount(models: readonly ModelOption[]): number {
  return models.filter(m => m.is_local && m.installed).length;
}

/**
 * The model to select while the person has not picked one: an installed
 * local model first (it answers with no key) unless Ollama is reported down,
 * then the first cloud model whose provider is healthy. When nothing is known
 * to be reachable — the health check has not answered yet, or everything is
 * down — an installed local model or else the first row, so the picker is
 * not blank. '' while the list is empty.
 */
export function defaultModelId(models: readonly ModelOption[], health: readonly ProviderState[]): string {
  if (models.length === 0) return '';
  const healthy = new Map(health.map(p => [p.name, p.healthy]));
  const local = models.find(m => m.is_local && m.installed && healthy.get(m.provider) !== false);
  if (local) return local.model_id;
  const cloud = models.find(m => !m.is_local && healthy.get(m.provider) === true);
  if (cloud) return cloud.model_id;
  return (models.find(m => m.is_local && m.installed) ?? models[0]).model_id;
}

/** The selected model: the person's own pick whenever there is one — a
 * default never replaces it — otherwise `defaultModelId`. */
export function selectedModelId(
  picked: string,
  models: readonly ModelOption[],
  health: readonly ProviderState[],
): string {
  return picked || defaultModelId(models, health);
}

/**
 * The `model` / `provider` fields of an Ask request for the selected model.
 * A local model is named by its Ollama tag, which only Ollama can serve, so
 * the request says so; without `provider` the router is free to hand the tag
 * to a cloud provider. A cloud model goes out as before, by id alone.
 */
export function modelRequest(
  models: readonly ModelOption[],
  selected: string,
): { model?: string; provider?: string } {
  if (!selected) return {};
  const row = models.find(m => m.model_id === selected);
  return row?.is_local ? { model: selected, provider: row.provider } : { model: selected };
}
