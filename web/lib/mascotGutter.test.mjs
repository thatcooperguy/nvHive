// Tests for lib/mascotGutter.ts — the strip of the viewport the mascot stands
// in, and the padding that keeps a page's buttons out of it
// (components/Mascot.tsx publishes it, app/models/page.tsx pads by it).
//
//     cd web && node --test lib/mascotGutter.test.mjs

import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  MASCOT_DEFAULT_WIDTH_PX,
  MASCOT_GUTTER_VAR,
  MASCOT_HIDDEN_DOT_PX,
  MASCOT_RIGHT_OFFSET,
  clearOfMascotPadding,
  clearOfMascotPx,
  mascotGutter,
} from './mascotGutter.ts';

// The Models page: a column of max-w-5xl (1024px) with p-6 (24px), centred in
// <main>; each catalog row has px-4 (16px) and ends in the Install button.
const COLUMN = { maxWidthPx: 1024, basePx: 24 };
const ROW_PADDING = 16;
const OFFSET_PX = 12; // 0.75rem at the default 16px root

/** Where things land, in px from the viewport's left edge. */
function layout(viewport, sidebar, mascotWidth = MASCOT_DEFAULT_WIDTH_PX) {
  const containerPx = viewport - sidebar;
  const gutterPx = OFFSET_PX * 2 + mascotWidth;
  const padding = clearOfMascotPx({ ...COLUMN, containerPx, gutterPx });
  const margin = Math.max(0, (containerPx - COLUMN.maxWidthPx) / 2);
  return {
    padding,
    installRight: viewport - margin - padding - ROW_PADDING,
    mascotLeft: viewport - OFFSET_PX - mascotWidth,
  };
}

// Sidebar widths: w-64 open, w-14 collapsed, none under 900px.
const VIEWPORTS = [
  ['1200x750, sidebar open', 1200, 256],
  ['1200x750, sidebar collapsed', 1200, 56],
  ['1440x900, sidebar open', 1440, 256],
  ['1440x900, sidebar collapsed', 1440, 56],
  ['1024 wide, sidebar open', 1024, 256],
  ['a phone, no sidebar', 390, 0],
  ['1920 wide, sidebar open', 1920, 256],
];

for (const [name, viewport, sidebar] of VIEWPORTS) {
  test(`${name}: the Install button ends left of the mascot`, () => {
    const { installRight, mascotLeft } = layout(viewport, sidebar);
    assert.ok(installRight <= mascotLeft, `${installRight} > ${mascotLeft}`);
  });
}

test('without the padding the 1200px layout does overlap (the defect)', () => {
  const containerPx = 1200 - 256;
  const margin = Math.max(0, (containerPx - COLUMN.maxWidthPx) / 2);
  const installRight = 1200 - margin - COLUMN.basePx - ROW_PADDING;
  assert.ok(installRight > 1200 - OFFSET_PX - MASCOT_DEFAULT_WIDTH_PX);
});

test('a window wide enough keeps its original padding, so its layout does not move', () => {
  assert.equal(layout(1440, 256).padding, 24);
  assert.equal(layout(1920, 256).padding, 24);
});

test('a narrow window gets the whole strip', () => {
  assert.equal(layout(1200, 256).padding, 88);
  assert.equal(layout(390, 0).padding, 88);
});

test('a wider sprite widens the strip with it', () => {
  const { installRight, mascotLeft, padding } = layout(1200, 256, 96);
  assert.equal(padding, 120);
  assert.ok(installRight <= mascotLeft);
});

test('a hidden mascot leaves only its dot to clear', () => {
  const { installRight, mascotLeft, padding } = layout(1200, 256, MASCOT_HIDDEN_DOT_PX);
  assert.equal(padding, 38);
  assert.ok(installRight <= mascotLeft);
});

test('the published strip is offset + widget + offset, as a CSS length', () => {
  assert.equal(MASCOT_RIGHT_OFFSET, '0.75rem');
  assert.equal(mascotGutter(64), 'calc(0.75rem * 2 + 64px)');
  assert.equal(mascotGutter(MASCOT_HIDDEN_DOT_PX), 'calc(0.75rem * 2 + 14px)');
});

test('the CSS padding is the same formula, falling back to the bundled sprite', () => {
  assert.equal(MASCOT_GUTTER_VAR, '--nvh-mascot-gutter');
  assert.equal(
    clearOfMascotPadding({ maxWidth: '64rem', basePadding: '1.5rem' }),
    'max(1.5rem, calc(var(--nvh-mascot-gutter, calc(0.75rem * 2 + 64px)) - max(0px, (100% - 64rem) / 2)))',
  );
});
