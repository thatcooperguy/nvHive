// Real-browser checks of the first-run path against a live nvHive stack.
//
//   node scripts/demo/verify.js            every check
//   node scripts/demo/verify.js stop ask   only these
//
// Needs the API (NVH_API, default http://127.0.0.1:8000), the WebUI (NVH_WEB,
// default http://127.0.0.1:3000) and at least one local chat model in Ollama.
// It deletes every conversation of the API it talks to before most checks, so
// point it at a scratch NVH_HOME, never at a home you care about. See README.md.
//
// Why this exists: 0.47.0's release commit lost the first answer of every new
// Wizard thread, and nothing noticed, because the smoke check posts to the API
// and the web tests pin source text. These checks drive the real page.
const { chromium } = require('playwright');

const BASE = process.env.NVH_WEB || 'http://127.0.0.1:3000';
const API = process.env.NVH_API || 'http://127.0.0.1:8000';
const results = [];
const ok = (name, pass, detail = '') => {
  results.push({ name, pass });
  console.log((pass ? 'PASS ' : 'FAIL ') + name + (detail ? '  — ' + detail : ''));
};

async function conversations() {
  const r = await fetch(API + '/v1/conversations?limit=100');
  const body = await r.json();
  return Array.isArray(body) ? body : (body.data?.conversations || body.conversations || body.data || []);
}
async function wipe() {
  for (const c of await conversations()) await fetch(API + '/v1/conversations/' + c.id, { method: 'DELETE' });
}
const text = page => page.evaluate(() => document.body.innerText);
const hasButton = (page, label) =>
  page.evaluate(l => Array.from(document.querySelectorAll('button')).some(b => b.innerText.trim() === l), label);
const stopShowing = () => Array.from(document.querySelectorAll('button')).some(b => b.innerText.trim() === 'Stop');
async function settle(page, ms = 7000) {
  await page.waitForTimeout(ms);
  await page.locator('button[aria-label="Dismiss welcome back panel"]').first().click({ timeout: 1200 }).catch(() => {});
  await page.locator('button[aria-label="Dismiss tip"]').first().click({ timeout: 1200 }).catch(() => {});
}
async function waitFor(page, fn, arg, timeout = 120000) {
  try { await page.waitForFunction(fn, arg, { timeout }); return true; } catch { return false; }
}
const escapeRe = s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

const LONG = 'Write a detailed 700 word essay about the history of graphics processors. Do not use any tools.';
const STOPPED = 'Stopped. The answer above is as far as it got.';
const STOPPED_EMPTY = 'Stopped before the answer started.';

async function ask(page, message) {
  await page.click('textarea');
  await page.keyboard.type(message);
  await page.keyboard.press('Enter');
}

const checks = {
  // The regression 0.47.1 exists for: the first question of a new thread shows its answer.
  async first(page) {
    await wipe();
    await page.goto(BASE + '/', { waitUntil: 'load' }); await settle(page);
    await ask(page, 'In one sentence, what is this machine good for?');
    // An answer is on the page when the turn is over and its footer (provider · model · time) is there.
    // What the model says is its own business; that it is shown is ours.
    const answered = await waitFor(page, () => {
      const stop = Array.from(document.querySelectorAll('button')).some(b => b.innerText.trim() === 'Stop');
      return !stop && /OLLAMA\s*·/i.test(document.body.innerText);
    }, null, 180000);
    await page.waitForTimeout(2000); // the sidebar and the session pill re-read the server when the turn ends
    const t = await text(page);
    const reply = (t.split('what is this machine good for?').pop() || '').split(/OLLAMA\s*·/i)[0].replace(/\s+/g, ' ').trim();
    ok('first: the first question of a new thread shows its answer', answered && reply.length > 20 && !t.includes('OR JUMP STRAIGHT IN'), reply.slice(0, 90));
    const convs = await conversations();
    ok('first: one conversation, with its title and both messages', convs.length === 1 && convs[0].message_count === 2 && !!convs[0].title,
      JSON.stringify(convs.map(c => [c.title?.slice(0, 30), c.message_count])));
    ok('first: the sidebar row shows the title and the count without a reload', /2 msgs/.test(t));
    ok('first: the session pill says the answer was local', /local only/.test(t), (t.match(/Session[^\n]*/) || [''])[0]);
    const footer = (t.match(/OLLAMA\s*·\s*([^\s·]+)/i) || [])[1] || '';
    const tags = await (await fetch(API + '/v1/ollama/models')).json();
    const installed = (tags.data?.models || tags.models || tags.data || []).map(m => (m.name || m.model || '').toLowerCase());
    ok('first: the footer names a model that is installed', !!footer && installed.some(n => n === footer.toLowerCase()), 'footer=' + footer);
  },

  async stop(page) {
    await wipe();
    await page.goto(BASE + '/', { waitUntil: 'load' }); await settle(page);
    await ask(page, LONG);
    ok('stop: Send becomes Stop while the answer streams', await waitFor(page, stopShowing, null, 30000));
    // a few hundred characters of ANSWER (the question itself is on the page too)
    const len0 = (await text(page)).length;
    ok('stop: the answer starts streaming', await waitFor(page, n => document.body.innerText.length > n + 350, len0, 150000));
    await page.locator('button', { hasText: /^Stop$/ }).first().click();
    await page.waitForTimeout(1500);
    const t = await text(page);
    ok('stop: the thread says Stopped under the partial answer', t.includes(STOPPED));
    ok('stop: the button is Send again', await hasButton(page, 'Send') && !(await hasButton(page, 'Stop')));
    const err = t.match(/Wizard chat failed|API is offline|AbortError/i);
    ok('stop: no error is shown', !err, err ? err[0] : '');
    const partial = (t.split('Do not use any tools.').pop() || '').split('Stopped. The answer above')[0].replace(/\s+/g, ' ').trim();
    await page.waitForTimeout(2500); // the server stores a stopped turn from a background task
    const convs = await conversations();
    ok('stop: the question and the partial answer are stored', convs.length === 1 && convs[0].message_count === 2 && !!convs[0].title,
      JSON.stringify(convs.map(c => [c.title?.slice(0, 30), c.message_count])));
    ok('stop: the sidebar row has its title and count without a reload', /2 msgs/.test(await text(page)));
    await page.reload({ waitUntil: 'load' }); await settle(page, 6000);
    const after = (await text(page)).replace(/\s+/g, ' ');
    const head = partial.slice(0, 40);
    ok('stop: a reload shows the partial answer and the Stopped line again', after.includes(STOPPED) && head.length > 10 && after.includes(head),
      'partial starts: ' + head);
    ok('stop: the reloaded thread is not the empty state', !after.includes('OR JUMP STRAIGHT IN'));
  },

  async 'stop-early'(page) {
    await wipe();
    await page.goto(BASE + '/', { waitUntil: 'load' }); await settle(page);
    await ask(page, LONG);
    await waitFor(page, stopShowing, null, 30000);
    await page.locator('button', { hasText: /^Stop$/ }).first().click();
    await page.waitForTimeout(1500);
    ok('stop-early: a turn stopped before any text says so in plain words', (await text(page)).includes(STOPPED_EMPTY) && await hasButton(page, 'Send'));
    await page.waitForTimeout(2500);
    const convs = await conversations();
    ok('stop-early: the question is stored, the thread is not an untitled empty row',
      convs.length === 1 && convs[0].message_count === 2 && !!convs[0].title, JSON.stringify(convs.map(c => [c.title?.slice(0, 30), c.message_count])));
    await page.reload({ waitUntil: 'load' }); await settle(page, 6000);
    const after = await text(page);
    ok('stop-early: a reload shows the question and the same line', after.includes(STOPPED_EMPTY) && after.includes('700 word essay') && !after.includes('OR JUMP STRAIGHT IN'));
  },

  async esc(page) {
    await wipe();
    await page.goto(BASE + '/', { waitUntil: 'load' }); await settle(page);
    await ask(page, LONG);
    await waitFor(page, stopShowing, null, 30000);
    const len0 = (await text(page)).length;
    await waitFor(page, n => document.body.innerText.length > n + 200, len0, 150000);
    await page.keyboard.press('Escape');
    await page.waitForTimeout(1500);
    const t = await text(page);
    ok('esc: Escape in the composer stops the answer', t.includes(STOPPED) && await hasButton(page, 'Send'), (t.match(/Stopped[^\n]*/) || [''])[0]);
    await ask(page, 'Reply with the single word ready.');
    const answered = await waitFor(page, () => {
      const stop = Array.from(document.querySelectorAll('button')).some(b => b.innerText.trim() === 'Stop');
      return !stop && /ready/i.test(document.body.innerText.split('single word ready.').slice(1).join(' '));
    }, null, 120000);
    ok('esc: the next message is answered normally', answered);
  },

  async 'esc-elsewhere'(page) {
    await wipe();
    await page.goto(BASE + '/', { waitUntil: 'load' }); await settle(page);
    await ask(page, LONG);
    await waitFor(page, stopShowing, null, 30000);
    // Esc typed in another field (the sidebar's search box) belongs to that field.
    await page.locator('input[placeholder^="Search chats"]').first().click();
    await page.keyboard.type('gpu');
    await page.keyboard.press('Escape');
    await page.waitForTimeout(800);
    ok('esc-elsewhere: Esc in the sidebar search box does not stop the answer', await hasButton(page, 'Stop') || !(await text(page)).includes('Stopped'));
    // Esc with the Debug Report open closes the dialog, and the answer goes on.
    await page.locator('button[aria-label="Open debug report"]').click();
    await page.waitForTimeout(700);
    await page.keyboard.press('Escape');
    await page.waitForTimeout(800);
    ok('esc-elsewhere: Esc with a dialog open does not stop the answer', !(await text(page)).includes('Stopped'));
    await page.locator('button', { hasText: /^Stop$/ }).first().click({ timeout: 5000 }).catch(() => {});
  },

  async starter(page) {
    await wipe();
    await page.goto(BASE + '/?starter=' + encodeURIComponent('Reply with exactly: hello from the starter'), { waitUntil: 'load' });
    await settle(page, 5000);
    await waitFor(page, () => {
      const stop = Array.from(document.querySelectorAll('button')).some(b => b.innerText.trim() === 'Stop');
      return !stop && /hello from the starter/i.test(document.body.innerText);
    }, null, 120000);
    await page.waitForTimeout(2500);
    const url = new URL(page.url());
    ok('starter: the parameter leaves the URL and c= arrives', !url.searchParams.has('starter') && url.searchParams.has('c'), page.url());
    const before = await conversations();
    ok('starter: exactly one conversation was created', before.length === 1 && before[0].message_count === 2, JSON.stringify(before.map(c => c.message_count)));
    await page.reload({ waitUntil: 'load' }); await settle(page, 7000);
    await page.waitForTimeout(4000);
    const after = await conversations();
    ok('starter: a reload resumes the thread and sends nothing',
      after.length === 1 && after[0].message_count === 2 && /hello from the starter/i.test(await text(page)) && !(await hasButton(page, 'Stop')),
      JSON.stringify(after.map(c => c.message_count)));
  },

  async ask(page) {
    await wipe();
    await page.goto(BASE + '/', { waitUntil: 'load' }); await settle(page);
    await page.locator('button', { hasText: /^Ask$/ }).first().click();
    await page.waitForTimeout(2500);
    const t = await text(page);
    const local = (t.match(/INSTALLED LOCAL MODELS\s*(\d+)/i) || [])[1];
    const current = (t.match(/CURRENT MODEL\s*([^\n]+)/i) || [])[1];
    // What Ollama really has, minus embedding models: the page must agree with it.
    const tags = await (await fetch(API + '/v1/ollama/models')).json();
    const installed = (tags.data?.models || tags.models || tags.data || [])
      .map(m => m.name || m.model || '').filter(n => n && !/embed|bert/i.test(n));
    ok('ask: the hero counts the installed local chat models', Number(local) === installed.length && installed.length > 0, `page=${local} ollama=${installed.length}`);
    const base = (installed[0] || '').split(':')[0];
    ok('ask: the current model is an installed one, not a keyless cloud model', !!base && (current || '').toLowerCase().includes(base.toLowerCase()), 'current=' + current);
    ok('ask: no install offer when a model is installed', !/INSTALL RECOMMENDED LOCAL MODEL/i.test(t));
    await ask(page, 'Reply with the single word: pong');
    const got = await waitFor(page, () => /pong/i.test(document.body.innerText.split('single word: pong').slice(1).join(' ')), null, 120000);
    await page.waitForTimeout(1500);
    const tail = (await text(page)).split('single word: pong').slice(1).join(' ');
    ok('ask: a question in Ask mode is answered by the local model', got && new RegExp('ollama|' + escapeRe(base), 'i').test(tail), tail.slice(0, 120).replace(/\s+/g, ' '));
    const bubble = await page.evaluate(() => {
      const el = document.querySelector('.chat-user-bubble'); if (!el) return null;
      const cs = getComputedStyle(el); return { bg: cs.backgroundColor, color: cs.color };
    });
    ok('ask: the user bubble uses the theme-aware class', !!bubble, JSON.stringify(bubble));
  },

  async models(page) {
    for (const [w, h] of [[1200, 750], [1440, 900]]) {
      await page.setViewportSize({ width: w, height: h });
      await page.goto(BASE + '/models', { waitUntil: 'load' }); await settle(page, 6000);
      const r = await page.evaluate(() => {
        const buttons = Array.from(document.querySelectorAll('button')).filter(b => /^install$/i.test(b.innerText.trim()));
        let blocked = 0, visible = 0;
        for (const b of buttons) {
          const box = b.getBoundingClientRect();
          if (box.bottom < 0 || box.top > innerHeight) continue;
          visible++;
          const top = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
          if (!(top === b || b.contains(top))) blocked++;
        }
        return { visible, blocked };
      });
      ok(`models ${w}x${h}: every visible Install button is clickable (mascot clear)`, r.visible > 0 && r.blocked === 0, JSON.stringify(r));
    }
    await page.setViewportSize({ width: 1200, height: 750 });
  },

  async sidebar(page) {
    for (const path of ['/', '/models']) {
      await page.goto(BASE + path, { waitUntil: 'load' }); await settle(page, 5000);
      const r = await page.evaluate(() => {
        const box = el => { if (!el) return null; const b = el.getBoundingClientRect(); return [Math.round(b.top), Math.round(b.bottom)]; };
        const buttons = Array.from(document.querySelectorAll('button'));
        return {
          vh: innerHeight,
          collapse: box(buttons.find(b => /collapse sidebar|expand sidebar/i.test(b.title || ''))),
          settings: box(buttons.find(b => /^Settings/.test(b.innerText.trim()))),
          debug: box(document.querySelector('button[aria-label="Open debug report"]')),
        };
      });
      const clear = r.collapse && r.debug && r.settings && r.collapse[1] <= r.debug[0] && r.settings[1] <= r.collapse[0] && r.debug[1] <= r.vh;
      ok(`sidebar ${path}: Settings, Collapse and Debug Report do not overlap and fit the window`, !!clear, JSON.stringify(r));
    }
  },

  async debug(page) {
    await page.goto(BASE + '/', { waitUntil: 'load' }); await settle(page);
    await page.locator('button[aria-label="Open debug report"]').click();
    await waitFor(page, () => /--- SERVICES/.test((document.querySelector('[role="dialog"]') || document.body).innerText), null, 90000);
    const t = await page.evaluate(() => (document.querySelector('[role="dialog"]') || document.body).innerText);
    const home = (process.env.USERPROFILE || process.env.HOME || '').replace(/\\/g, '/').split('/').filter(Boolean).pop() || '';
    const leak = home && new RegExp('(Users|home)[\\\\/]+' + escapeRe(home), 'i').test(t);
    ok('debug: the account name does not appear in a home path', !leak, leak ? 'found ' + home : '');
    ok('debug: the report says what is masked', /masked as \[redacted\]/i.test(t));
    ok('debug: the report has its sections', /--- SUMMARY/.test(t) && /--- SERVICES/.test(t) && t.length > 1200, 'chars=' + t.length);
  },
};

(async () => {
  const wanted = process.argv.slice(2);
  const names = wanted.length ? wanted : Object.keys(checks);
  const browser = await chromium.launch({ headless: true });
  for (const name of names) {
    if (!checks[name]) { ok(name + ': is a known check', false, 'have: ' + Object.keys(checks).join(', ')); continue; }
    const ctx = await browser.newContext({ viewport: { width: 1200, height: 750 }, colorScheme: 'dark' });
    const page = await ctx.newPage();
    page.on('pageerror', e => console.log('  PAGEERROR', String(e).slice(0, 200)));
    try { await checks[name](page); } catch (e) { ok(name + ': ran without throwing', false, String(e.message).slice(0, 300)); }
    await ctx.close();
  }
  await browser.close();
  const failed = results.filter(r => !r.pass);
  console.log(`\n${results.length - failed.length}/${results.length} checks passed`);
  process.exit(failed.length ? 1 : 0);
})();
