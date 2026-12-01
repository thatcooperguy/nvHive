"""Assemble a recorded scene (raw/<scene>/fNNNNN.png + frames.json) into a GIF with ffmpeg.

usage: python assemble.py <scene> <out.gif> [--fps 12] [--width 900] [--hold 2.5] [--colors 160]
                          [--speed label=factor ...] [--cut label] [--max-seconds N]

Timeline: frames carry CDP timestamps; marks (label, frame index) split the take into segments.
`--speed sent=6` plays the segment that starts at mark `sent` six times faster (until the next
mark). `--cut label` drops that segment entirely. Nothing is reordered or invented: every output
frame is a captured frame, and the README captions say when a wait was shortened.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("out")
    ap.add_argument("--fps", type=float, default=12)
    ap.add_argument("--width", type=int, default=900)
    ap.add_argument("--hold", type=float, default=2.5)
    ap.add_argument("--colors", type=int, default=160)
    ap.add_argument("--speed", action="append", default=[])
    ap.add_argument("--cut", action="append", default=[])
    ap.add_argument("--max-seconds", type=float, default=0)
    a = ap.parse_args()

    src = ROOT / "raw" / a.scene
    meta = json.loads((src / "frames.json").read_text(encoding="utf-8"))
    frames = meta["frames"]
    if not frames:
        sys.exit("no frames")
    marks = sorted(meta.get("marks", []), key=lambda m: m["frame"])
    speeds = {k: float(v) for k, v in (s.split("=", 1) for s in a.speed)}
    cuts = set(a.cut)

    # per-frame speed factor / cut flag from the segment the frame falls in
    def segment_of(idx: int) -> str | None:
        label = None
        for m in marks:
            if m["frame"] <= idx:
                label = m["label"]
            else:
                break
        return label

    out_t = 0.0
    timeline: list[tuple[float, str]] = []  # (output time, file)
    for i, f in enumerate(frames):
        label = segment_of(i)
        dt = (frames[i + 1]["t"] - f["t"]) if i + 1 < len(frames) else 0.0
        dt = max(0.0, min(dt, 5.0))  # a screencast gap is a still screen; never hold one longer than 5 s
        if label in cuts:
            continue
        timeline.append((out_t, f["file"]))
        out_t += dt / speeds.get(label, 1.0)
    total = out_t + a.hold
    if a.max_seconds and total > a.max_seconds:
        print(f"WARNING: {total:.1f}s exceeds --max-seconds {a.max_seconds}")

    # resample to a fixed frame rate: at each tick show the latest captured frame
    step = 1.0 / a.fps
    seq = ROOT / "raw" / (a.scene + "-seq")
    shutil.rmtree(seq, ignore_errors=True)
    seq.mkdir(parents=True)
    n = 0
    j = 0
    t = 0.0
    while t <= total:
        while j + 1 < len(timeline) and timeline[j + 1][0] <= t:
            j += 1
        shutil.copyfile(src / timeline[j][1], seq / f"s{n:05d}.png")
        n += 1
        t += step

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    vf = (
        f"scale={a.width}:-1:flags=lanczos,split[a][b];"
        f"[a]palettegen=max_colors={a.colors}:stats_mode=diff[p];"
        f"[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
    )
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", str(seq / "s%05d.png"),
           "-vf", vf, "-loop", "0", str(out)]
    subprocess.run(cmd, check=True)
    shutil.rmtree(seq, ignore_errors=True)
    size = out.stat().st_size
    print(f"{out.name}: {n} frames, {total:.1f}s, {size / 1e6:.2f} MB "
          f"(segments: {[(m['label'], m['frame']) for m in marks]})")


if __name__ == "__main__":
    main()
