# scripts/demo

Two tools that drive the real WebUI in a headless browser against a live API
and a local model:

- `rec.js` + `scenes.js` + `assemble.py` record the GIFs in the README and the
  stills in `docs/WEBUI.md`;
- `verify.js` checks the first-run path the way a person meets it: the first
  question shows its answer, Stop, a reload, a starter link, Ask on the local
  model, the Models page, the Debug Report.

They exist because of 0.47.0. Its release commit lost the first answer of
every new Wizard thread, and nothing noticed: the smoke check posts to the
API and the web tests pin source text. Recording the README's GIFs was the
first thing that drove the page end to end. Run `verify.js` before any
release; it is the check CI does not have yet (see the roadmap).

Nothing here fakes product output. The page is the real WebUI, the answers
come from the model that is installed, and the only thing drawn on top is a
pointer and a click ring, because a headless browser has no visible cursor.
`assemble.py` can shorten a wait (`--speed`); every output frame is a
captured frame, and the README says where a wait was shortened.

## One-time setup

Playwright is not a project dependency. Install it beside these scripts (the
folder is ignored by git) and fetch its browser:

```bash
npm install --no-save --prefix scripts/demo playwright@1.56.1
```

```bash
npx --prefix scripts/demo playwright install chromium
```

`assemble.py` needs `ffmpeg` on the PATH.

## A clean stack to record against

Use a scratch `NVH_HOME` so the take shows a first run and none of your own
threads, notes or keys. `verify.js` and the scenes delete every conversation
of the API they talk to. Start the API without the CLI so no key is read from
your keyring (`nvh serve` loads keyring keys; this does not):

```bash
NVH_HOME=/tmp/nvh-demo NVH_LEGACY_MIGRATION=0 python -c "from nvh.api.server import run_server; run_server(host='127.0.0.1', port=8000)"
```

Pick a home whose path has no `tmp`, `temp`, `cache`, `var` or `run` in it if
you do not want the Wizard to warn about ephemeral storage on camera, and no
account name if the take will be published (the Memory page shows the path).

Build and serve the WebUI as a production build (the dev server draws its own
badge over the sidebar):

```bash
npm --prefix web run build
```

```bash
npm --prefix web run start -- -p 3000 -H 127.0.0.1
```

Ollama must be running with at least one chat model.

## Check the first-run path

```bash
node scripts/demo/verify.js
```

Every line is `PASS` or `FAIL`; the exit code is non-zero if anything failed.
Name checks to run only some: `node scripts/demo/verify.js first stop ask`.
`NVH_WEB` and `NVH_API` override the two addresses.

## Record

One scene per run; frames go to `scripts/demo/raw/<scene>/`:

```bash
node scripts/demo/rec.js first-answer
```

```bash
python scripts/demo/assemble.py first-answer docs/screenshots/first-answer.gif --fps 10 --width 960 --speed sent=2.5 --hold 3
```

The scenes: `first-answer` (a starter, a tool run, the answer), `remember` (a
confirmation card, **Run**, the note in Memory), `tour` (the four modes, the
sidebar, Settings) and `stills` (three PNGs; run it with `REC_W=1440
REC_H=900`). A scene marks points in its timeline (`sent`, `answered`, ...);
`--speed <mark>=<factor>` plays the stretch that starts at a mark faster, and
`--cut <mark>` drops it. A local model does not say the same thing twice, so
watch a take before you keep it: `first-answer` is worth retaking until the
Wizard runs a tool, which it does most of the time.
