// Tests for lib/modelChoice.ts — the model list behind Ask's picker and the
// chat home's hero (app/page.tsx), and which model is selected by default.
//
//     cd web && node --test lib/modelChoice.test.mjs

import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  defaultModelId,
  installedChatModels,
  installedLocalCount,
  isEmbeddingModel,
  localModelKey,
  mergeModelOptions,
  modelRequest,
  selectedModelId,
} from './modelChoice.ts';

// The machine the defect was found on: one chat model pulled by hand (not a
// row of any catalog), one embedding model, no cloud key. The capability
// catalog lists cloud rows only; the bundled catalog flags nothing installed.
const CLOUD = [
  { model_id: 'gpt-4.1', provider: 'openai', display_name: 'GPT-4.1', input_cost_per_1m_tokens: '2', supports_vision: true },
  { model_id: 'groq/openai/gpt-oss-20b', provider: 'groq', display_name: 'GPT-OSS 20B (Groq)', input_cost_per_1m_tokens: '0.075' },
  { model_id: 'minimax-m3', provider: 'llm7', display_name: 'MiniMax M3 (LLM7)', input_cost_per_1m_tokens: null },
];
const STUDIO = [
  { install_target: 'gemma3:4b', title: 'Gemma 3 4B', installed: false },
  { install_target: 'nomic-embed-text', title: 'Nomic Embed Text', installed: false },
];
const ON_DISK = [
  { name: 'nomic-embed-text:latest', details: { family: 'nomic-bert', families: ['nomic-bert'] } },
  { name: 'gemma4:e4b', details: { family: 'gemma4', families: ['gemma4'] } },
];
const HEALTH = [
  { name: 'llm7', healthy: false },
  { name: 'ollama', healthy: true },
];

const ids = models => models.map(m => m.model_id);

test('an installed model that no catalog names is in the list, first, as a free local model', () => {
  const models = mergeModelOptions({ catalog: CLOUD, studio: STUDIO, installed: ON_DISK });
  assert.deepEqual(models[0], {
    model_id: 'gemma4:e4b',
    provider: 'ollama',
    display_name: 'gemma4:e4b',
    is_local: true,
    installed: true,
    cost_tier: 'free',
    supports_vision: false,
  });
  assert.deepEqual(ids(models), ['gemma4:e4b', 'gpt-4.1', 'groq/openai/gpt-oss-20b', 'minimax-m3']);
});

test('that machine: one installed local model, selected, and asked of Ollama', () => {
  const models = mergeModelOptions({ catalog: CLOUD, studio: STUDIO, installed: ON_DISK });
  assert.equal(installedLocalCount(models), 1);
  const selected = selectedModelId('', models, HEALTH);
  assert.equal(selected, 'gemma4:e4b');
  assert.deepEqual(modelRequest(models, selected), { model: 'gemma4:e4b', provider: 'ollama' });
});

test('embedding models never appear, whichever source names them', () => {
  const models = mergeModelOptions({
    catalog: [
      ...CLOUD,
      { model_id: 'ollama/nomic-embed-text', provider: 'ollama', display_name: 'Nomic Embed Text' },
    ],
    studio: [{ install_target: 'nomic-embed-text', title: 'Nomic Embed Text', installed: true }],
    installed: [
      { name: 'nomic-embed-text:latest', details: { family: 'nomic-bert' } },
      { name: 'mxbai-embed-large:latest' },
      // No "embed" in the name: Ollama's BERT family is what marks it.
      { name: 'bge-m3:latest', details: { family: 'bert', families: ['bert'] } },
      { name: 'all-minilm:latest', details: { families: ['bert'] } },
    ],
  });
  assert.deepEqual(ids(models), ['gpt-4.1', 'groq/openai/gpt-oss-20b', 'minimax-m3']);
  assert.equal(installedLocalCount(models), 0);
});

test('isEmbeddingModel reads the name and Ollama’s family, and nothing else', () => {
  assert.equal(isEmbeddingModel('nomic-embed-text'), true);
  assert.equal(isEmbeddingModel('qwen3-embedding:0.6b'), true);
  assert.equal(isEmbeddingModel('bge-m3', { family: 'bert' }), true);
  assert.equal(isEmbeddingModel('gemma4:e4b', { family: 'gemma4', families: ['gemma4'] }), false);
  assert.equal(isEmbeddingModel('llama3.2-vision', { families: 'bert' }), false);
  assert.equal(isEmbeddingModel('qwen3:8b'), false);
});

test('installedChatModels keeps Ollama’s order and drops embedders and nameless rows', () => {
  assert.deepEqual(
    installedChatModels([...ON_DISK, { name: '  ' }, { name: 'qwen3:8b' }]).map(m => m.name),
    ['gemma4:e4b', 'qwen3:8b'],
  );
  assert.deepEqual(installedChatModels([ON_DISK[0]]), []);
});

test('a local model named by three sources is listed once, with the catalog’s name', () => {
  const models = mergeModelOptions({
    catalog: [
      { model_id: 'ollama/gemma3:4b', provider: 'ollama', display_name: 'Gemma 3 4B (catalog)', supports_vision: true },
      { model_id: 'ollama/moondream', provider: 'ollama', display_name: 'Moondream' },
    ],
    studio: [
      { install_target: 'gemma3:4b', title: 'Gemma 3 4B', installed: true },
      { install_target: 'moondream', title: 'Moondream 2', installed: true },
    ],
    installed: [{ name: 'gemma3:4b' }, { name: 'moondream:latest' }],
  });
  assert.deepEqual(ids(models), ['gemma3:4b', 'moondream:latest']);
  assert.deepEqual(models.map(m => m.display_name), ['Gemma 3 4B', 'Moondream 2']);
  assert.equal(models[0].supports_vision, true, 'the capability catalog says it sees images; the tag alone would not');
  assert.equal(models[1].supports_vision, true, 'no catalog flag: the tag is what is left to go on');
  assert.equal(installedLocalCount(models), 2);
});

test('localModelKey: one spelling per local model', () => {
  assert.equal(localModelKey('ollama/gemma3:4b'), 'gemma3:4b');
  assert.equal(localModelKey('Moondream:latest'), 'moondream');
  assert.equal(localModelKey(' moondream '), 'moondream');
  assert.equal(localModelKey('qwen3:8b'), 'qwen3:8b');
});

test('the bundled catalog’s installed flag still counts when Ollama’s list could not be read', () => {
  const models = mergeModelOptions({
    catalog: CLOUD,
    studio: [{ install_target: 'llama3.2-vision', title: 'Llama 3.2 Vision', installed: true }, ...STUDIO],
  });
  assert.deepEqual(models[0], {
    model_id: 'llama3.2-vision',
    provider: 'ollama',
    display_name: 'Llama 3.2 Vision',
    is_local: true,
    installed: true,
    cost_tier: 'free',
    supports_vision: true,
  });
  assert.equal(installedLocalCount(models), 1);
});

test('a catalog row for a local model nobody confirmed is listed but not counted as installed', () => {
  const models = mergeModelOptions({
    catalog: [{ model_id: 'ollama/qwen3:8b', provider: 'ollama', display_name: 'Qwen 3 8B' }, ...CLOUD],
  });
  assert.equal(models[0].model_id, 'ollama/qwen3:8b');
  assert.equal(models[0].is_local, true);
  assert.equal(models[0].installed, false);
  assert.equal(installedLocalCount(models), 0);
  // …and it is not what an untouched picker lands on while a cloud provider answers.
  assert.equal(defaultModelId(models, [{ name: 'openai', healthy: true }]), 'gpt-4.1');
});

test('every model id appears once: a local tag wins over a cloud row with the same id', () => {
  const models = mergeModelOptions({
    catalog: [{ model_id: 'gpt-oss:20b', provider: 'llm7', display_name: 'GPT-OSS 20B (LLM7)' }],
    installed: [{ name: 'gpt-oss:20b' }],
  });
  assert.equal(models.length, 1);
  assert.equal(models[0].provider, 'ollama');
});

test('cloud rows keep their cost tier and vision flag', () => {
  const models = mergeModelOptions({ catalog: CLOUD });
  assert.deepEqual(models.map(m => m.cost_tier), ['high', 'low', 'free']);
  assert.deepEqual(models.map(m => m.supports_vision), [true, false, false]);
  assert.equal(models.every(m => m.is_local === false && m.installed === undefined), true);
});

test('nothing loaded is an empty list and no selection', () => {
  assert.deepEqual(mergeModelOptions({}), []);
  assert.equal(defaultModelId([], HEALTH), '');
  assert.equal(selectedModelId('', [], []), '');
  assert.deepEqual(modelRequest([], ''), {});
});

// ── the default ─────────────────────────────────────────────────────────────

const WITH_LOCAL = mergeModelOptions({ catalog: CLOUD, installed: ON_DISK });

test('the default is the installed local model when no cloud provider is healthy', () => {
  assert.equal(defaultModelId(WITH_LOCAL, HEALTH), 'gemma4:e4b');
  assert.equal(defaultModelId(WITH_LOCAL, [{ name: 'ollama', healthy: true }]), 'gemma4:e4b');
});

test('the local model is also the default before the health check has answered', () => {
  assert.equal(defaultModelId(WITH_LOCAL, []), 'gemma4:e4b');
});

test('with Ollama reported down the default is the first healthy cloud model', () => {
  const health = [{ name: 'ollama', healthy: false }, { name: 'groq', healthy: true }];
  assert.equal(defaultModelId(WITH_LOCAL, health), 'groq/openai/gpt-oss-20b');
});

test('with nothing reachable the default is still the installed local model, not a keyless cloud one', () => {
  const health = [{ name: 'ollama', healthy: false }, { name: 'llm7', healthy: false }];
  assert.equal(defaultModelId(WITH_LOCAL, health), 'gemma4:e4b');
});

test('without a local model the default is the first cloud model whose provider is healthy', () => {
  const models = mergeModelOptions({ catalog: CLOUD });
  assert.equal(defaultModelId(models, [{ name: 'openai', healthy: false }, { name: 'groq', healthy: true }]), 'groq/openai/gpt-oss-20b');
  // A provider the health check does not list has no key: it is not "healthy".
  assert.equal(defaultModelId(models, [{ name: 'llm7', healthy: true }]), 'minimax-m3');
  // Nothing known yet: the first row, so the picker is not blank.
  assert.equal(defaultModelId(models, []), 'gpt-4.1');
});

test('an explicit choice is never overridden', () => {
  // A cloud model with no healthy provider, picked on a machine with a local model.
  assert.equal(selectedModelId('gpt-4.1', WITH_LOCAL, HEALTH), 'gpt-4.1');
  // Whatever the health check says later.
  assert.equal(selectedModelId('gpt-4.1', WITH_LOCAL, [{ name: 'openai', healthy: false }]), 'gpt-4.1');
  assert.equal(selectedModelId('gemma4:e4b', WITH_LOCAL, [{ name: 'ollama', healthy: false }, { name: 'groq', healthy: true }]), 'gemma4:e4b');
  // Even a model the list does not carry (the command palette can name one).
  assert.equal(selectedModelId('some/other-model', WITH_LOCAL, HEALTH), 'some/other-model');
});

// ── the request ─────────────────────────────────────────────────────────────

test('a cloud model is requested by id alone, as before', () => {
  assert.deepEqual(modelRequest(WITH_LOCAL, 'gpt-4.1'), { model: 'gpt-4.1' });
  assert.deepEqual(modelRequest(WITH_LOCAL, 'some/other-model'), { model: 'some/other-model' });
});

test('a local model is requested from its own provider', () => {
  assert.deepEqual(modelRequest(WITH_LOCAL, 'gemma4:e4b'), { model: 'gemma4:e4b', provider: 'ollama' });
  const catalogLocal = mergeModelOptions({
    catalog: [{ model_id: 'ollama/qwen3:8b', provider: 'ollama', display_name: 'Qwen 3 8B' }],
  });
  assert.deepEqual(modelRequest(catalogLocal, 'ollama/qwen3:8b'), { model: 'ollama/qwen3:8b', provider: 'ollama' });
});
