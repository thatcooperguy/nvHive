// Tests for lib/markdownBlocks.ts — which block each line of an answer is
// (components/ChatMessage.tsx renders them), above all the number an ordered
// item shows and where a fenced code block starts and ends.
//
//     cd web && node --test lib/markdownBlocks.test.mjs

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { markdownBlocks } from './markdownBlocks.ts';

const doc = (...lines) => lines.join('\n');
const kinds = content => markdownBlocks(content).map(block => block.kind);
/** The numbers the ordered items of `content` show, in order. */
const numbers = content => markdownBlocks(content)
  .filter(block => block.kind === 'ordered')
  .map(block => block.number);
const codeBlocks = content => markdownBlocks(content).filter(block => block.kind === 'code');

// ── the number an ordered item shows ────────────────────────────────────────

test('a tight list shows 1, 2, 3', () => {
  const content = doc('1. Install Ollama', '2. Pull a model', '3. Run it');
  assert.deepEqual(markdownBlocks(content), [
    { kind: 'ordered', number: '1', text: 'Install Ollama' },
    { kind: 'ordered', number: '2', text: 'Pull a model' },
    { kind: 'ordered', number: '3', text: 'Run it' },
  ]);
});

test('a loose list keeps counting across the blank lines between its items', () => {
  // The regression: the usual shape of a setup answer read 1. / 1. / 1.
  const content = doc('1. Install Ollama', '', '2. Pull a model', '', '3. Run it');
  assert.deepEqual(numbers(content), ['1', '2', '3']);
  assert.deepEqual(kinds(content), ['ordered', 'blank', 'ordered', 'blank', 'ordered']);
});

test('an indented continuation line between two items does not restart the count', () => {
  const content = doc('1. Install Ollama', '   Use the installer from the site.', '2. Pull a model');
  assert.deepEqual(numbers(content), ['1', '2']);
  assert.deepEqual(kinds(content), ['ordered', 'paragraph', 'ordered']);
});

test('a fenced block between two items does not restart the count', () => {
  const content = doc('1. Install Ollama:', '```bash', 'curl x | sh', '```', '2. Pull a model', '3. Run it');
  assert.deepEqual(numbers(content), ['1', '2', '3']);
  assert.deepEqual(kinds(content), ['ordered', 'code', 'ordered', 'ordered']);
  assert.deepEqual(codeBlocks(content), [{ kind: 'code', lang: 'bash', code: 'curl x | sh' }]);
});

test('a list that really starts again at 1 after a paragraph shows 1 again', () => {
  const content = doc('1. A', '2. B', '', 'Then, on the other machine:', '', '1. C', '2. D');
  assert.deepEqual(numbers(content), ['1', '2', '1', '2']);
});

test('the number is the one the line was written with, whatever it is', () => {
  assert.deepEqual(numbers(doc('3. third', '4. fourth')), ['3', '4']);
  assert.deepEqual(numbers(doc('9. nine', '10. ten', '11. eleven')), ['9', '10', '11']);
  // A sentence that opens with a year keeps the year.
  assert.deepEqual(markdownBlocks('2024. The first release.'), [
    { kind: 'ordered', number: '2024', text: 'The first release.' },
  ]);
});

// ── a fenced block under a list item ────────────────────────────────────────

test('a fence indented under a list item is a code block, without that indentation', () => {
  // The regression: this rendered as stray backticks and three loose paragraphs.
  const content = doc(
    '1. Pull a model:',
    '   ```bash',
    '   ollama pull gemma3:4b',
    '   ```',
    '2. Run it',
  );
  assert.deepEqual(markdownBlocks(content), [
    { kind: 'ordered', number: '1', text: 'Pull a model:' },
    { kind: 'code', lang: 'bash', code: 'ollama pull gemma3:4b' },
    { kind: 'ordered', number: '2', text: 'Run it' },
  ]);
});

test('code under an indented fence keeps its own indentation', () => {
  const content = doc('   ```python', '   def f():', '       return 1', '   ```');
  assert.deepEqual(codeBlocks(content), [{ kind: 'code', lang: 'python', code: 'def f():\n    return 1' }]);
  // A tab is one character of indentation, like a space.
  assert.deepEqual(codeBlocks(doc('\t```', '\techo hi', '\t```')), [{ kind: 'code', lang: '', code: 'echo hi' }]);
});

test('an indented block also ends at a fence that is indented less, or not at all', () => {
  const content = doc('1. Run:', '   ```', '   nvh status', '```', 'Done.');
  assert.deepEqual(kinds(content), ['ordered', 'code', 'paragraph']);
  assert.equal(codeBlocks(content)[0].code, 'nvh status');
});

test('a deeper fence inside a code block is part of the code', () => {
  // A README shown as code, with a fenced example of its own: the block that
  // opened at the left margin ends only at the left margin, as it did before
  // indented fences opened a block.
  const content = doc('```markdown', 'Usage:', '', '    ```', '    nvh status', '    ```', '```', 'after');
  assert.deepEqual(kinds(content), ['code', 'paragraph']);
  assert.equal(codeBlocks(content)[0].code, doc('Usage:', '', '    ```', '    nvh status', '    ```'));
});

test('a closing fence a little deeper than its indented opener still closes the block', () => {
  // The regression: the closing fence one space deeper was not a close, and
  // everything after it was shown as code.
  const content = doc(
    '1. Pull a model:',
    '  ```bash',
    '   ollama pull gemma3:4b',
    '   ```',
    '2. Run it',
    '',
    'Then open the chat.',
  );
  assert.deepEqual(kinds(content), ['ordered', 'code', 'ordered', 'blank', 'paragraph']);
  assert.deepEqual(numbers(content), ['1', '2']);
  assert.equal(codeBlocks(content).length, 1);
  assert.ok(!codeBlocks(content)[0].code.includes('Run it'));
});

test('a block opened at the left margin ends only at the left margin', () => {
  // The allowance is for an indented opener. A fence one to three deep inside
  // a left-margin block (a docstring showing markdown) is code, as before.
  const content = doc('```py', 'def f():', '  ```', '  inner', '   ```', '```', 'After.');
  assert.deepEqual(kinds(content), ['code', 'paragraph']);
  assert.ok(codeBlocks(content)[0].code.includes('inner'));
});

test('a fence four deeper than an indented opener stays inside the code', () => {
  const content = doc('- Example:', '  ```md', '      ```', '  still code', '  ```', 'After.');
  assert.deepEqual(kinds(content), ['bullet', 'code', 'paragraph']);
  assert.ok(codeBlocks(content)[0].code.includes('still code'));
});

test('a block that is still streaming runs to the end of what has arrived', () => {
  assert.deepEqual(markdownBlocks(doc('Run this:', '```bash', 'ollama pull gem')), [
    { kind: 'paragraph', text: 'Run this:' },
    { kind: 'code', lang: 'bash', code: 'ollama pull gem' },
  ]);
  assert.deepEqual(markdownBlocks('```'), [{ kind: 'code', lang: '', code: '' }]);
});

// ── every other line is what it was ─────────────────────────────────────────

test('headings, bullets, rules, blank lines and paragraphs', () => {
  const content = doc('# One', '## Two', '### Three', '#### Four', '- dash', '* star', '---', '***', '', 'Plain text.');
  assert.deepEqual(markdownBlocks(content), [
    { kind: 'heading', level: 1, text: 'One' },
    { kind: 'heading', level: 2, text: 'Two' },
    { kind: 'heading', level: 3, text: 'Three' },
    { kind: 'paragraph', text: '#### Four' },
    { kind: 'bullet', text: 'dash' },
    { kind: 'bullet', text: 'star' },
    { kind: 'rule' },
    { kind: 'rule' },
    { kind: 'blank' },
    { kind: 'paragraph', text: 'Plain text.' },
  ]);
});

test('only "<digits>. " at the left margin is an ordered item', () => {
  for (const line of ['1.no space', '1) bracket', '  2. indented', 'v1. not digits', '1.']) {
    assert.deepEqual(markdownBlocks(line), [{ kind: 'paragraph', text: line }], line);
  }
});

test('an empty answer is one blank line, and the input is split on newlines only', () => {
  assert.deepEqual(markdownBlocks(''), [{ kind: 'blank' }]);
  assert.deepEqual(kinds('a\n\nb'), ['paragraph', 'blank', 'paragraph']);
});
