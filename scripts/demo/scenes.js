// Scenes for rec.js. Each drives the real WebUI; st.rec(true) starts keeping frames and
// st.mark(label) names a point in the timeline that assemble.py can speed up or cut.
// See README.md in this folder for the stack a scene needs.

const settle = async (st, ms = 8000) => {
  await st.wait(ms);
  await st.page.locator('button[aria-label="Dismiss welcome back panel"]').first().click({ timeout: 1500 }).catch(() => {});
  await st.page.waitForFunction(() => !document.body.innerText.includes('Auto-restarting'), null, { timeout: 60000 }).catch(() => {});
  // A proactive mascot tip is about the recording machine (a full disk, say); close it before the take.
  await st.page.locator('button[aria-label="Dismiss tip"]').first().click({ timeout: 1500 }).catch(() => {});
  await st.wait(600);
};

// Wait until the page text stops changing for quietMs.
const waitStable = async (st, quietMs = 3000, maxMs = 180000) => {
  const t0 = Date.now(); let last = -1, lastChange = Date.now();
  while (Date.now() - t0 < maxMs) {
    const len = await st.page.evaluate(() => document.body.innerText.length);
    if (len !== last) { last = len; lastChange = Date.now(); }
    if (Date.now() - lastChange >= quietMs) return true;
    await st.wait(250);
  }
  return false;
};

// Wait for the Wizard's turn to finish: Send is back (it reads Stop while a turn streams) and the text is quiet.
const waitAnswer = async (st, maxMs = 300000) => {
  const t0 = Date.now();
  await st.wait(1200);
  while (Date.now() - t0 < maxMs) {
    const busy = await st.page.evaluate(() => Array.from(document.querySelectorAll('button')).some(b => b.innerText.trim() === 'Stop'));
    if (!busy) { await waitStable(st, 1500, 20000); return (Date.now() - t0) / 1000; }
    await st.wait(300);
  }
  return -1;
};

// The demo home is a scratch NVH_HOME: every take starts with no conversations.
const API = process.env.NVH_API || 'http://127.0.0.1:8000';
const wipeConversations = async () => {
  const r = await fetch(API + '/v1/conversations?limit=100');
  const body = await r.json();
  const list = Array.isArray(body) ? body : (body.data?.conversations || body.conversations || body.data || []);
  for (const c of list) await fetch(API + '/v1/conversations/' + c.id, { method: 'DELETE' });
  return list.length;
};

const dumpText = async (st, label) => {
  const text = await st.page.evaluate(() => (document.querySelector('main') || document.body).innerText.replace(/\s+/g, ' ').slice(0, 2500));
  console.log(label, text);
};

module.exports = {
  // The first question: the guided first run, one click on a starter, a real answer from the local model.
  // The END line it prints says whether the Wizard ran a tool ("Wizard used ..."); retake until it did.
  async 'first-answer'(st, { BASE }) {
    console.log('wiped', await wipeConversations());
    await st.page.goto(BASE + '/', { waitUntil: 'load', timeout: 120000 });
    await settle(st);
    await st.glide(760, 330, 10);
    st.rec(true); st.mark('start');
    await st.wait(1600);
    await st.click('button:has-text("What can my GPU run right now")', 900);
    await st.wait(700);
    await st.click('button:has-text("Send")', 800);
    st.mark('sent');
    const secs = await waitAnswer(st);
    st.mark('answered');
    console.log('answer seconds', secs);
    await st.wait(3000);
    st.rec(false);
    await st.shot('first-answer-end');
    await dumpText(st, 'END');
  },

  // It asks before it acts: a "remember" request becomes a confirmation card, Run saves the note,
  // and the Memory page lists it.
  async 'remember'(st, { BASE }) {
    console.log('wiped', await wipeConversations());
    await st.page.goto(BASE + '/', { waitUntil: 'load', timeout: 120000 });
    await settle(st);
    await st.glide(700, 420, 10);
    st.rec(true); st.mark('start');
    await st.wait(900);
    await st.click('textarea', 700);
    await st.type('Remember that my render box is called hydra and has two RTX 3090s.', 34);
    await st.wait(500);
    await st.page.keyboard.press('Enter');
    st.mark('sent');
    console.log('turn seconds', await waitAnswer(st));
    st.mark('card');
    await st.wait(2200);
    // The model composes the note's title; read it off the card so the Memory page can be checked for it.
    const title = await st.page.evaluate(() => {
      const m = document.body.innerText.match(/"title"\s*:\s*"([^"]+)"/);
      return m ? m[1] : null;
    });
    console.log('note title', title);
    await st.click(st.page.locator('button', { hasText: /^Run$/ }).last(), 900);
    st.mark('confirmed');
    // The card turns to DONE when the note is written and indexed (the first save loads the
    // embedding model, so this can take a few seconds).
    await st.page.locator('text=Open in vault').first().waitFor({ state: 'visible', timeout: 90000 });
    st.mark('done');
    await st.wait(2400);
    await st.click(st.page.locator('a', { hasText: 'Open in vault' }).first(), 800);
    st.mark('memory');
    await st.page.waitForURL('**/vault**', { timeout: 20000 }).catch(() => {});
    await waitStable(st, 1500, 20000);
    // Bring the saved note into view if the page did not scroll to it.
    const note = st.page.getByText(title || 'Render Box', { exact: !!title }).first();
    await note.waitFor({ state: 'attached', timeout: 20000 });
    const inView = async () => { const b = await note.boundingBox(); return !!b && b.y > 120 && b.y < 560; };
    await st.glide(720, 430, 500);
    for (let i = 0; i < 60 && !(await inView()); i++) { await st.page.mouse.wheel(0, 110); await st.wait(120); }
    await st.wait(600);
    await st.moveTo(note, 700);
    await st.wait(3200);
    st.rec(false);
    await st.shot('remember-end');
  },

  // One home: four modes in the top bar, five destinations in the sidebar, the rest under Settings.
  async 'tour'(st, { BASE }) {
    await st.page.goto(BASE + '/', { waitUntil: 'load', timeout: 120000 });
    await settle(st);
    await st.glide(640, 300, 10);
    st.rec(true); st.mark('start');
    await st.wait(1000);
    const mode = name => st.page.locator('button', { hasText: new RegExp('^' + name + '$') }).first();
    await st.click(mode('Ask'), 800); await st.wait(1300);
    await st.click(mode('Convene'), 500); await st.wait(1700);
    await st.click(mode('Poll'), 500); await st.wait(1300);
    await st.click(mode('Wizard'), 500); await st.wait(900);
    st.mark('models');
    await st.click('a:has-text("Models")', 900);
    await st.page.waitForURL('**/models**', { timeout: 20000 }).catch(() => {});
    await waitStable(st, 1200, 20000);
    await st.glide(720, 430, 600);
    for (let i = 0; i < 6; i++) { await st.page.mouse.wheel(0, 90); await st.wait(170); }
    await st.wait(1500);
    st.mark('settings');
    await st.click('button:has-text("Settings")', 900);
    await st.wait(900);
    await st.click('a:has-text("Connections")', 600);
    await st.page.waitForURL('**/providers**', { timeout: 20000 }).catch(() => {});
    await waitStable(st, 1200, 20000);
    await st.wait(2200);
    st.mark('home');
    await st.click('a:has-text("Chat")', 800);
    await st.page.waitForURL(u => new URL(u).pathname === '/', { timeout: 20000 }).catch(() => {});
    await st.wait(2200);
    st.rec(false);
    await st.shot('tour-end');
  },

  // Stills for docs/WEBUI.md (run with REC_W=1440 REC_H=900): the chat home, Models, Connections.
  async 'stills'(st, { BASE }) {
    console.log('wiped', await wipeConversations());
    const hidePointer = () => st.page.evaluate(() => {
      for (const id of ['demo-cursor', 'demo-ring']) { const c = document.getElementById(id); if (c) c.style.display = 'none'; }
    });
    for (const [path, name] of [['/', 'still-chat-home'], ['/models', 'still-models'], ['/providers', 'still-connections']]) {
      await st.page.goto(BASE + path, { waitUntil: 'load', timeout: 120000 });
      await settle(st, path === '/' ? 8000 : 6000);
      await hidePointer();
      await st.wait(600);
      await st.shot(name);
    }
  },
};
