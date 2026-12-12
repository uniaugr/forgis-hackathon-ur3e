#!/usr/bin/env python3
"""Fit the overhead-camera (cam2) pixel -> robot base xy mapping used by scripts/scene_perception.py.

Two passes over N >= 6 marks spread over the table (tape crosses, the corners of the checkerboard sheet, ...):
  1. FREEDRIVE: you guide the tool tip onto each mark by hand, press Enter; its tcp xy is recorded.   (someone at the e-stop)
  2. CLICK: the arm is moved away, the camera image opens, you click the same marks in the same order.
Writes config/overhead_homography.json and prints the worst residual. Put the marks at the height you will detect
boxes at (the crate rim, ~0.13 m: tape on a spare crate's rim) or accept a few cm of parallax on the boxes (see docs/pipeline.md).

Needs CELL_TOKEN (and opencv). Uses only freedrive, state() and image(): the same calls as teach_pose.py.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_perception import HOMOGRAPHY_FILE, PixelToTable  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default=os.environ.get("CELL_HOST", "192.168.252.40"))
    ap.add_argument("--camera", default="cam2")
    ap.add_argument("-n", type=int, default=6, help="number of marks (>= 4, 6+ recommended)")
    ap.add_argument("--out", default=str(HOMOGRAPHY_FILE))
    args = ap.parse_args()
    token = os.environ.get("CELL_TOKEN", "").strip()
    if not token or not sys.stdin.isatty():
        ap.error("set CELL_TOKEN and run in an interactive terminal")
    import cv2
    from cell_api import Cell

    cell = Cell(args.host, token)
    tip_xy = []
    print("PASS 1: guide the tool tip onto mark i with the arm in freedrive, Enter to record. Ctrl-C aborts (freedrive is released).")
    try:
        cell.freedrive(True)
        for i in range(args.n):
            input(f"  mark {i + 1}/{args.n}: tip on the mark, then Enter ")
            st = cell.state()
            tip_xy.append(st["tcp_pose"][:2])
            print("    recorded", np.round(st["tcp_pose"][:3], 3).tolist())
    finally:
        print(cell.freedrive(False))
    input("PASS 2: move the arm out of the camera's view (e.g. python move_home.py), then press Enter to open the image ")
    img = np.asarray(cell.image_array(args.camera))
    h, w = img.shape[:2]
    clicks: list = []
    view = img.copy()

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < args.n:
            clicks.append((x, y))
            cv2.circle(view, (x, y), 8, (0, 0, 255), 2)
            cv2.putText(view, str(len(clicks)), (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.namedWindow("cam", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("cam", on_mouse)
    print(f"click the {args.n} marks in order 1..{args.n}; the window closes by itself")
    while len(clicks) < args.n:
        cv2.imshow("cam", view)
        if cv2.waitKey(30) == 27:
            print("aborted")
            return 1
    cv2.waitKey(400)
    cv2.destroyAllWindows()
    norm = [(x / w, y / h) for x, y in clicks]
    p2t = PixelToTable.from_pairs(norm, tip_xy)
    err = p2t.residual_m(norm, tip_xy)
    p2t.save(Path(args.out), pairs=[{"norm_px": list(a), "xy": list(map(float, b))} for a, b in zip(norm, tip_xy)])
    print(f"saved {args.out}; worst residual {err * 1000:.1f} mm" + ("  <- LARGE: redo (mis-clicked mark or wrong order?)" if err > 0.01 else ""))
    return 0 if err <= 0.01 else 1


if __name__ == "__main__":
    raise SystemExit(main())
