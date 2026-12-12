#!/usr/bin/env python3
"""Make one MP4 per generated episode: overhead and wrist cameras side by side, scenario and task on top.

  /opt/isaaclab-venv/bin/python scripts/episode_videos.py sim_data/scen_v1            # finished scenarios only
  /opt/isaaclab-venv/bin/python scripts/episode_videos.py sim_data/scen_v1 --only S11

Writes <batch>/_videos/<scenario>_ep_XXXX.mp4 (H.264, plays in VS Code and browsers). Skips videos that exist.
Runs at low CPU priority with one encoder thread, so it can run next to the generator.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np

W_HALF, H = 640, 480
BANNER = 64


def finished(batch: Path) -> list[str]:
    path = batch / "summary.jsonl"
    if not path.is_file():
        return []
    done = []
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("accepted", 0) >= r.get("target", 1) and r["id"] not in done:
            done.append(r["id"])
    return done


def frame(ep: Path, name: str, banner: list[str], idx: int, n: int) -> np.ndarray:
    ov = cv2.imread(str(ep / "cam_overhead" / name))
    wr = cv2.imread(str(ep / "cam_wrist" / name))
    canvas = np.full((H + BANNER, 2 * W_HALF, 3), 255, np.uint8)
    if ov is not None:
        canvas[BANNER:, :W_HALF] = cv2.resize(ov, (W_HALF, H))
    if wr is not None:
        h = int(wr.shape[0] * W_HALF / wr.shape[1])
        y = BANNER + (H - h) // 2
        canvas[y:y + h, W_HALF:] = cv2.resize(wr, (W_HALF, h))
    for k, text in enumerate(banner):
        cv2.putText(canvas, text, (10, 24 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"frame {idx}/{n - 1}", (2 * W_HALF - 140, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (90, 90, 90), 1, cv2.LINE_AA)
    return canvas


def make_video(ep: Path, scen: dict, out: Path) -> None:
    meta = json.loads((ep / "meta.json").read_text())
    names = sorted(p.name for p in (ep / "cam_overhead").glob("*.jpg"))
    c = scen.get("counts", {})
    banner = [
        f"{scen.get('id', '?')} {ep.name}: {scen.get('pieces', '?')} pieces (blue {c.get('blue', '?')} / black "
        f"{c.get('black', '?')} / beige {c.get('beige', '?')}), {scen.get('pile', '?')} pile, {scen.get('look', '?')} "
        f"look, {scen.get('jitter', '?')} jitter",
        f"TASK: {meta.get('task', '?')}   (target {meta.get('target_variant', '?')}, {meta.get('visual_dr', '?')})",
    ]
    fps = int(meta.get("fps", 15))
    cmd = ["nice", "-n", "19", "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{2 * W_HALF}x{H + BANNER}", "-r", str(fps), "-i", "-", "-threads", "1", "-c:v", "libx264",
           "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i, name in enumerate(names):
        proc.stdin.write(frame(ep, name, banner, i, len(names)).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {ep}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("batch", type=Path)
    ap.add_argument("--only", default="", help="Comma-separated scenario ids (default: every finished one).")
    args = ap.parse_args()
    os.nice(10)
    ids = [x.strip() for x in args.only.split(",") if x.strip()] or finished(args.batch)
    out_dir = args.batch / "_videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    made = 0
    for sid in ids:
        sdir = args.batch / sid
        scen = json.loads((sdir / "scenario.json").read_text()) if (sdir / "scenario.json").is_file() else {"id": sid}
        for ep in sorted(sdir.glob("ep_*")):
            out = out_dir / f"{sid}_{ep.name}.mp4"
            if out.exists() or not (ep / "meta.json").is_file():
                continue
            make_video(ep, scen, out)
            made += 1
        print(f"{sid}: done", flush=True)
    print(f"Made {made} video(s) in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
