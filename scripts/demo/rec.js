// Record real nvHive WebUI sessions as PNG frame sequences (CDP screencast) for GIF assembly.
// usage: node rec.js <scene> [--probe]
//   frames -> raw/<scene>/fNNNNN.png, timings -> raw/<scene>/frames.json
// Nothing here fakes product output: the page is the real WebUI against the real API and a real local model.
// The only overlay is a drawn pointer (headless Chromium has no visible cursor) and a click ring.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const BASE = process.env.NVH_WEB || 'http://127.0.0.1:3000';
const W = Number(process.env.REC_W || 1200), H = Number(process.env.REC_H || 750);
const ROOT = __dirname;

const CURSOR = `
(() => {
  if (window.__demoCursor) return;
  window.__demoCursor = true;
  const mount = () => {
    const c = document.createElement('div');
    c.id = 'demo-cursor';
    c.style.cssText = 'position:fixed;left:0;top:0;width:22px;height:22px;z-index:2147483647;pointer-events:none;transform:translate(-100px,-100px);transition:none;';
    c.innerHTML = '<svg width="22" height="22" viewBox="0 0 22 22" xmlns="http://www.w3.org/2000/svg"><path d="M3 2 L3 17 L7.2 13.4 L10 19.6 L12.6 18.4 L9.8 12.4 L15.4 12.4 Z" fill="#ffffff" stroke="#111111" stroke-width="1.3" stroke-linejoin="round"/></svg>';
    document.documentElement.appendChild(c);
    const ring = document.createElement('div');
    ring.id = 'demo-ring';
    ring.style.cssText = 'position:fixed;left:0;top:0;width:34px;height:34px;margin:-17px 0 0 -17px;border-radius:50%;border:2px solid #76b900;z-index:2147483646;pointer-events:none;opacity:0;transform:translate(-100px,-100px) scale(0.4);';
    document.documentElement.appendChild(ring);
    document.addEventListener('mousemove', e => {
      c.style.transform = 'translate(' + (e.clientX - 3) + 'px,' + (e.clientY - 2) + 'px)';
    }, true);
    document.addEventListener('mousedown', e => {
      ring.style.transition = 'none';
      ring.style.opacity = '0.95';
      ring.style.transform = 'translate(' + e.clientX + 'px,' + e.clientY + 'px) scale(0.4)';
      requestAnimationFrame(() => {
        ring.style.transition = 'transform 380ms ease-out, opacity 380ms ease-out';
        ring.style.transform = 'translate(' + e.clientX + 'px,' + e.clientY + 'px) scale(1.25)';
        ring.style.opacity = '0';
      });
    }, true);
  };
  if (document.documentElement && document.readyState !== 'loading') mount();
  else document.addEventListener('DOMContentLoaded', mount);
})();`;

class Stage {
  constructor(page, cdp, dir) {
    this.page = page; this.cdp = cdp; this.dir = dir;
    this.frames = []; this.marks = []; this.recording = false; this.n = 0;
    this.x = W / 2; this.y = H / 2;
  }
  async startScreencast() {
    this.cdp.on('Page.screencastFrame', f => {
      this.cdp.send('Page.screencastFrameAck', { sessionId: f.sessionId }).catch(() => {});
      if (!this.recording) return;
      const file = `f${String(this.n++).padStart(5, '0')}.png`;
      fs.writeFileSync(path.join(this.dir, file), Buffer.from(f.data, 'base64'));
      this.frames.push({ file, t: f.metadata.timestamp });
    });
    await this.cdp.send('Page.startScreencast', { format: 'png', everyNthFrame: 1 });
  }
  rec(on = true) { this.recording = on; }
  // mark(label): a named point in the timeline; assemble.py can cap or stretch the gap that follows.
  mark(label) { this.marks.push({ label, t: Date.now() / 1000, frame: this.n }); }
  async wait(ms) { await this.page.waitForTimeout(ms); }
  async center(target) {
    const loc = typeof target === 'string' ? this.page.locator(target).first() : target;
    await loc.waitFor({ state: 'visible', timeout: 30000 });
    await loc.scrollIntoViewIfNeeded().catch(() => {});
    const b = await loc.boundingBox();
    if (!b) throw new Error('no box for ' + target);
    return { x: b.x + b.width / 2, y: b.y + b.height / 2 };
  }
  async glide(x, y, ms = 650) {
    const sx = this.x, sy = this.y, steps = Math.max(8, Math.round(ms / 16));
    for (let i = 1; i <= steps; i++) {
      const p = i / steps, e = p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;
      await this.page.mouse.move(sx + (x - sx) * e, sy + (y - sy) * e);
      await this.page.waitForTimeout(16);
    }
    this.x = x; this.y = y;
  }
  async moveTo(target, ms) { const c = await this.center(target); await this.glide(c.x, c.y, ms); return c; }
  async click(target, ms) {
    await this.moveTo(target, ms);
    await this.wait(180);
    await this.page.mouse.down(); await this.wait(70); await this.page.mouse.up();
    await this.wait(250);
  }
  async type(text, delay = 38) { await this.page.keyboard.type(text, { delay }); }
  async shot(name) { await this.page.screenshot({ path: path.join(ROOT, 'raw', name + '.png') }); }
}

async function main() {
  const scene = process.argv[2];
  const probe = process.argv.includes('--probe');
  const scenes = require('./scenes.js');
  if (!scenes[scene]) { console.error('unknown scene; have: ' + Object.keys(scenes).join(', ')); process.exit(2); }
  const dir = path.join(ROOT, 'raw', scene);
  fs.rmSync(dir, { recursive: true, force: true });
  fs.mkdirSync(dir, { recursive: true });

  const browser = await chromium.launch({ headless: true });
  const context = await browser.newContext({ viewport: { width: W, height: H }, colorScheme: 'dark', deviceScaleFactor: 1 });
  await context.addInitScript(CURSOR);
  const page = await context.newPage();
  page.on('requestfailed', r => console.log('FAILED', r.method(), r.url(), r.failure() && r.failure().errorText));
  page.on('console', m => { if (m.type() === 'error') console.log('CONSOLE', m.text().slice(0, 240)); });
  page.on('response', r => { if (r.status() >= 400) console.log('HTTP', r.status(), r.request().method(), r.url()); });
  const cdp = await context.newCDPSession(page);
  const st = new Stage(page, cdp, dir);
  await st.startScreencast();
  const t0 = Date.now();
  try {
    await scenes[scene](st, { BASE, W, H, probe });
  } catch (e) {
    console.error('SCENE ERROR', e.message);
    await page.screenshot({ path: path.join(ROOT, 'raw', scene + '-error.png') }).catch(() => {});
    process.exitCode = 1;
  }
  st.rec(false);
  fs.writeFileSync(path.join(dir, 'frames.json'), JSON.stringify({ w: W, h: H, frames: st.frames, marks: st.marks }, null, 0));
  console.log(`DONE ${scene}: ${st.frames.length} frames, ${((Date.now() - t0) / 1000).toFixed(1)}s wall`);
  await browser.close();
}
main().catch(e => { console.error('ERR', e); process.exit(1); });
