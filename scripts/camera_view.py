#!/usr/bin/env python3
"""Live view of the cell's cameras for focusing and checking exposure. Read-only: moves nothing.

cell_api has no video stream, only single frames (`cell.image_array(name)`), so this polls each camera in its own
thread and shows the latest frame, as fast as the cell delivers (a few fps: the overhead Basler is set to 4 fps).

For each camera it shows:
  * the whole image, shrunk to fit, with a yellow box (CLICK on the image to move the box onto the blocks:
    focus is judged on a textured spot, not on the empty table),
  * the box at 1:1 pixels (the zoom): focus is judged on this, where blur is easy to see,
  * a SHARPNESS number (variance of the Laplacian of the box: higher = sharper) with its PEAK since the
    last reset. Turn the focus ring slowly until the number stops climbing, then go back to the peak.
  * a clipping warning when too many pixels are pure white (overexposed) or pure black.

    uv run --env-file .env python scripts/camera_view.py                 # cam1 and cam2
    uv run --env-file .env python scripts/camera_view.py --cameras cam2
    uv run --env-file .env python scripts/camera_view.py --no-window     # print numbers only (no GUI)

Keys: click on the image moves the box, r reset the peak, s save the current frames to captures/, q or Esc quit.
Run it from a normal terminal (the window is opened by OpenCV).
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from cell_api import Cell, CellError

CAPTURES = Path(__file__).resolve().parent.parent / "captures"
BOX_FRAC = 0.25  # the sharpness box: this fraction of the image width and height
DISPLAY_W = 640


def box(img: np.ndarray, center: tuple[float, float]) -> tuple[int, int, int, int]:
    """(y0, y1, x0, x1) in native pixels of the box around center (fractions of width and height), kept inside."""
    h, w = img.shape[:2]
    bh, bw = int(h * BOX_FRAC), int(w * BOX_FRAC)
    y0 = int(np.clip(center[1] * h - bh / 2, 0, h - bh))
    x0 = int(np.clip(center[0] * w - bw / 2, 0, w - bw))
    return y0, y0 + bh, x0, x0 + bw


def sharpness(img: np.ndarray, center: tuple[float, float] = (0.5, 0.5)) -> float:
    """Variance of the Laplacian of the box (grayscale, native pixels). Compare numbers of the SAME camera, scene
    and box only: it depends on the content, the exposure and the resolution."""
    y0, y1, x0, x1 = box(img, center)
    gray = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def clipping(img: np.ndarray) -> tuple[float, float]:
    """(% of pixels at white, % of pixels at black)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float((g >= 250).mean() * 100), float((g <= 5).mean() * 100)


class Feed(threading.Thread):
    """The latest frame of one camera, fetched in a loop."""

    def __init__(self, cell: Cell, name: str):
        super().__init__(daemon=True)
        self.cell, self.name = cell, name
        self.frame: np.ndarray | None = None
        self.fps = 0.0
        self.error = ""
        self.stop = False
        self.peak = 0.0
        self.center = (0.5, 0.5)

    def run(self) -> None:
        last = time.monotonic()
        while not self.stop:
            try:
                img = self.cell.image_array(self.name)
                self.frame, self.error = img, ""
                now = time.monotonic()
                self.fps = 0.8 * self.fps + 0.2 / max(now - last, 1e-3)
                last = now
            except CellError as e:
                self.error = str(e)
                time.sleep(0.5)


def compose(feed: Feed) -> np.ndarray | None:
    img = feed.frame
    if img is None:
        return None
    h, w = img.shape[:2]
    score = sharpness(img, feed.center)
    feed.peak = max(feed.peak, score)
    white, black = clipping(img)

    small = cv2.resize(img, (DISPLAY_W, int(h * DISPLAY_W / w)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    y0, y1, x0, x1 = box(img, feed.center)
    k = sw / w
    cv2.rectangle(small, (int(x0 * k), int(y0 * k)), (int(x1 * k), int(y1 * k)), (0, 255, 255), 1)

    # the box at native pixels, shown at the same width as the overview
    ch, cw = y1 - y0, x1 - x0
    zoom = cv2.resize(img[y0:y1, x0:x1], (DISPLAY_W, int(ch * DISPLAY_W / cw)), interpolation=cv2.INTER_NEAREST)
    out = np.vstack([small, zoom])
    colour = (0, 255, 0) if score >= 0.9 * feed.peak else (0, 200, 255)
    lines = [(f"{feed.name} {w}x{h}  {feed.fps:.1f} fps", (255, 255, 255)),
             (f"sharpness {score:8.1f}   peak {feed.peak:8.1f}", colour)]
    if white > 2 or black > 2:
        lines.append((f"clipping: {white:.0f}% white, {black:.0f}% black", (0, 0, 255)))
    if feed.error:
        lines.append((f"error: {feed.error[:60]}", (0, 0, 255)))
    cv2.rectangle(out, (0, 0), (DISPLAY_W, 12 + 22 * len(lines)), (0, 0, 0), -1)  # a dark strip under the text
    for i, (text, c) in enumerate(lines):
        cv2.putText(out, text, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 1, cv2.LINE_AA)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default=os.environ.get("CELL_HOST"))
    ap.add_argument("--token", default=os.environ.get("CELL_TOKEN"))
    ap.add_argument("--cameras", nargs="+", default=["cam1", "cam2"])
    ap.add_argument("--no-window", action="store_true", help="print the numbers, no GUI")
    ap.add_argument("--seconds", type=float, default=0, help="with --no-window: stop after this long (default: Ctrl-C)")
    args = ap.parse_args()
    if not args.host or not args.token:
        print("set CELL_HOST and CELL_TOKEN (or --host/--token)", file=sys.stderr)
        return 2
    cell = Cell(args.host, args.token, timeout_s=10.0)
    feeds = [Feed(cell, n) for n in args.cameras]
    for f in feeds:
        f.start()
    began = time.monotonic()

    def on_mouse(event, x, y, _flags, feed):
        if event == cv2.EVENT_LBUTTONDOWN and feed.frame is not None and y < int(
            feed.frame.shape[0] * DISPLAY_W / feed.frame.shape[1]
        ):  # a click on the overview (the top half) moves the box
            feed.center, feed.peak = (x / DISPLAY_W, y / (feed.frame.shape[0] * DISPLAY_W / feed.frame.shape[1])), 0.0

    if not args.no_window:
        for f in feeds:
            cv2.namedWindow(f.name)
            cv2.setMouseCallback(f.name, on_mouse, f)
    try:
        while True:
            panels = [compose(f) for f in feeds]
            if args.no_window:
                print("  ".join(f"{f.name}: sharp {sharpness(f.frame):.1f} (peak {f.peak:.1f}) {f.fps:.1f} fps"
                                for f in feeds if f.frame is not None) or "waiting for frames...")
                if args.seconds and time.monotonic() - began > args.seconds:
                    break
                time.sleep(1.0)
                continue
            for f, p in zip(feeds, panels):
                if p is not None:
                    cv2.imshow(f.name, p)
            key = cv2.waitKey(50) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                for f in feeds:
                    f.peak = 0.0
            if key == ord("s"):
                CAPTURES.mkdir(exist_ok=True)
                stamp = time.strftime("%Y%m%d-%H%M%S")
                for f in feeds:
                    if f.frame is not None:
                        cv2.imwrite(str(CAPTURES / f"{f.name}-{stamp}.jpg"), f.frame)
                print(f"saved to {CAPTURES}")
    except KeyboardInterrupt:
        pass
    finally:
        for f in feeds:
            f.stop = True
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
