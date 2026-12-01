/**
 * The strip of the viewport the mascot stands in, and how a page keeps out
 * of it (components/Mascot.tsx, app/models/page.tsx).
 *
 * The mascot is fixed near the bottom-right corner above the page content.
 * A page whose rows end in a button (the Models catalog's Install column)
 * would scroll those buttons under it: at 1200px wide the sprite covered
 * half of every Install button that passed its height. z-index cannot fix
 * that and the sprite has to stay clickable, so the page gives up the strip
 * instead: Mascot publishes the strip's width on <html> as a CSS variable
 * and the page pads its right side by it.
 *
 * Pure: no imports, no DOM. `node --test lib/mascotGutter.test.mjs`.
 */

/** The CSS variable <html> carries while the mascot is mounted. */
export const MASCOT_GUTTER_VAR = '--nvh-mascot-gutter';

/** The mascot's distance from the viewport's right edge (Mascot.tsx CORNER). */
export const MASCOT_RIGHT_OFFSET = '0.75rem';

/** Width of the dot a hidden mascot leaves in the same corner. */
export const MASCOT_HIDDEN_DOT_PX = 14;

/** Frame width of the bundled sprite sheet: what a page assumes until the
 * mascot has mounted and published its real width. */
export const MASCOT_DEFAULT_WIDTH_PX = 64;

/**
 * The strip's width for a mascot `widthPx` wide, as a CSS length: its offset
 * from the edge, the widget itself, and the same offset again so a button
 * never touches it.
 */
export function mascotGutter(widthPx: number): string {
  return `calc(${MASCOT_RIGHT_OFFSET} * 2 + ${widthPx}px)`;
}

/**
 * The right padding a centred column needs so nothing in it reaches the
 * strip, in px. `containerPx` is the width the column is centred in. A
 * column narrower than its container already has a margin beside it, and
 * only what that margin does not cover is added; a wide window keeps
 * `basePx` and its layout does not move.
 */
export function clearOfMascotPx(geometry: {
  containerPx: number;
  maxWidthPx: number;
  basePx: number;
  gutterPx: number;
}): number {
  const margin = Math.max(0, (geometry.containerPx - geometry.maxWidthPx) / 2);
  return Math.max(geometry.basePx, geometry.gutterPx - margin);
}

/**
 * `clearOfMascotPx` as a CSS `padding-right`, so the browser re-solves it on
 * every resize: `100%` is the container's width, and the variable falls back
 * to the bundled sprite's strip before the mascot mounts.
 */
export function clearOfMascotPadding(column: { maxWidth: string; basePadding: string }): string {
  const gutter = `var(${MASCOT_GUTTER_VAR}, ${mascotGutter(MASCOT_DEFAULT_WIDTH_PX)})`;
  const margin = `max(0px, (100% - ${column.maxWidth}) / 2)`;
  return `max(${column.basePadding}, calc(${gutter} - ${margin}))`;
}
