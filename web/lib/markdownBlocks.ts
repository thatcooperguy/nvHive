// The line rules of the in-house markdown renderer (MarkdownContent in
// components/ChatMessage.tsx): which block each line of an answer belongs
// to. No React, no DOM and no imports, so the rules are tested in Node.
//
// Two of the rules are here because the renderer had them wrong for the
// Wizard's setup answers, which are numbered steps with commands under them:
//
//   - An ordered item keeps the number its own line carries. Counting the
//     items of the current run instead started again at 1 after every blank
//     line, indented continuation line or code block between two steps, so a
//     three-step answer read 1. / 1. / 1.
//   - A ``` fence opens a code block however far it is indented. Under a
//     list item it is indented, and it was shown as stray backticks and
//     loose text.

/** One block of an answer, in source order. */
export type MarkdownBlock =
  | { kind: 'code'; lang: string; code: string }
  | { kind: 'heading'; level: 1 | 2 | 3; text: string }
  | { kind: 'bullet'; text: string }
  /** `number` is the digits the line was written with, never a count. */
  | { kind: 'ordered'; number: string; text: string }
  | { kind: 'rule' }
  | { kind: 'blank' }
  | { kind: 'paragraph'; text: string };

const BULLET = /^[-*] /;
const ORDERED_ITEM = /^(\d+)\. (.*)/;
const RULE = /^[-*]{3,}$/;

/** How far a ``` fence line is indented, or -1 when the line is not a fence. */
function fenceIndent(line: string): number {
  const text = line.trimStart();
  return text.startsWith('```') ? line.length - text.length : -1;
}

/**
 * True when `line` ends the code block whose opening fence was indented
 * `openIndent` characters. A fence at the left margin ends only at the left
 * margin, as it always has, so a deeper ``` inside the code (a docstring
 * showing markdown, say) stays part of the code. An indented fence (code
 * under a list item) ends at a fence up to three characters deeper than
 * itself, which is CommonMark's allowance: models often indent the closing
 * fence a space more than the opening one, and without the allowance the
 * rest of the answer was swallowed as code.
 */
function closesFence(line: string, openIndent: number): boolean {
  const indent = fenceIndent(line);
  return indent >= 0 && indent <= (openIndent === 0 ? 0 : openIndent + 3);
}

/** `line` without the first `width` characters of its indentation, at most. */
function withoutIndent(line: string, width: number): string {
  let cut = 0;
  while (cut < width && (line[cut] === ' ' || line[cut] === '\t')) cut++;
  return line.slice(cut);
}

/**
 * The blocks of `content`, one per line except a fenced code block, which
 * takes every line up to its closing fence — or to the end, for an answer
 * that is still streaming and has not closed it yet. Code under an indented
 * fence loses that indentation and keeps any of its own.
 */
export function markdownBlocks(content: string): MarkdownBlock[] {
  const lines = content.split('\n');
  const blocks: MarkdownBlock[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    i++;

    const indent = fenceIndent(line);
    if (indent >= 0) {
      const code: string[] = [];
      while (i < lines.length && !closesFence(lines[i], indent)) {
        code.push(withoutIndent(lines[i], indent));
        i++;
      }
      i++; // the closing fence
      blocks.push({ kind: 'code', lang: line.slice(indent + 3).trim(), code: code.join('\n') });
      continue;
    }

    if (line.startsWith('### ')) {
      blocks.push({ kind: 'heading', level: 3, text: line.slice(4) });
    } else if (line.startsWith('## ')) {
      blocks.push({ kind: 'heading', level: 2, text: line.slice(3) });
    } else if (line.startsWith('# ')) {
      blocks.push({ kind: 'heading', level: 1, text: line.slice(2) });
    } else if (BULLET.test(line)) {
      blocks.push({ kind: 'bullet', text: line.slice(2) });
    } else {
      const ordered = line.match(ORDERED_ITEM);
      if (ordered) {
        blocks.push({ kind: 'ordered', number: ordered[1], text: ordered[2] });
      } else if (RULE.test(line)) {
        blocks.push({ kind: 'rule' });
      } else if (line.trim() === '') {
        blocks.push({ kind: 'blank' });
      } else {
        blocks.push({ kind: 'paragraph', text: line });
      }
    }
  }

  return blocks;
}
