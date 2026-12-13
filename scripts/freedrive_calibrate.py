#!/usr/bin/env python3
"""Freedrive calibration helper: move the robot by hand and observe pixel shifts.

Enables freedrive, then streams cam1 with the detected object centroid overlaid.
Prints TCP pose and centroid pixel coords every frame so you can see exactly how
robot X/Y motion maps to image col/row shifts.

Procedure
---------
1. Place the coloured piece under the wrist camera.
2. Run this script — the arm goes slack immediately.
3. Push the arm ~20 mm in robot +X (towards the front of the cell).
   Watch the terminal: note how col and row change.
4. Return to roughly the original position.
5. Push ~20 mm in robot +Y (towards the left of the cell).
   Watch the terminal: note how col and row change.
6. Press Ctrl-C — freedrive turns off, results are summarised.

Usage
-----
    uv run python scripts/freedrive_calibrate.py --color blue
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

WRIST_CAMERA = "cam1"

COLOR_RANGES: dict[str, tuple[tuple, tuple]] = {
    "blue":  ((100,  80,  40), (130, 255, 255)),
    "black": ((  0,   0,   0), (180,  60,  70)),
    "beige": (( 10,  20, 140), ( 30,  90, 255)),
}
MIN_AREA_PX = 300


def detect_centroid(image: np.ndarray, color: str) -> Optional[tuple[int, int]]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lo, hi = COLOR_RANGES[color]
    mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = max(
        (cnt for cnt in contours if cv2.contourArea(cnt) >= MIN_AREA_PX),
        key=cv2.contourArea,
        default=None,
    )
    if best is None:
        return None
    M = cv2.moments(best)
    if M["m00"] == 0:
        return None
    return int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])


def load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def main() -> int:
    load_dotenv(ROOT / ".env")

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host",  default=os.environ.get("CELL_HOST", "192.168.252.40"))
    parser.add_argument("--token", default=os.environ.get("CELL_TOKEN"))
    parser.add_argument("--color", choices=list(COLOR_RANGES), default="blue")
    args = parser.parse_args()

    if not args.token:
        parser.error("Missing CELL_TOKEN.")

    from cell_api import Cell, CellError
    cell = Cell(args.host, args.token, timeout_s=5.0)

    s = cell.state()
    if s["mode"] != "ready" or s["moving"]:
        print("Robot not ready.", file=sys.stderr)
        return 1

    print("Enabling freedrive — arm goes slack. HOLD IT before pressing Enter.")
    input("Press Enter when you are holding the arm: ")
    print(cell.freedrive(True))
    print()
    print("Move the arm by hand and watch the numbers below.")
    print("  col = image column (0=left, increases right)")
    print("  row = image row    (0=top,  increases down)")
    print("  x/y = TCP in robot base frame (metres)")
    print()
    print("Ctrl-C to finish and see the summary.")
    print("-" * 65)

    readings: list[dict] = []
    prev_centroid = None

    try:
        while True:
            image = cell.image_array(WRIST_CAMERA)
            h, w = image.shape[:2]
            centroid = detect_centroid(image, args.color)
            state = cell.state()
            x, y = state["tcp_pose"][0], state["tcp_pose"][1]

            # annotate image
            out = image.copy()
            cx_img, cy_img = w // 2, h // 2
            cv2.line(out, (cx_img - 25, cy_img), (cx_img + 25, cy_img), (0, 255, 255), 1)
            cv2.line(out, (cx_img, cy_img - 25), (cx_img, cy_img + 25), (0, 255, 255), 1)
            if centroid:
                col, row = centroid
                cv2.circle(out, (col, row), 8, (0, 0, 255), -1)
                cv2.circle(out, (col, row), 8, (255, 255, 255), 2)
                cv2.line(out, (cx_img, cy_img), (col, row), (0, 200, 0), 1)
                err_col = col - cx_img
                err_row = row - cy_img
                cv2.putText(out, f"col={col}  row={row}  err=({err_col:+d},{err_row:+d})",
                            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(out, f"tcp  x={x:+.4f}  y={y:+.4f}",
                            (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # print to terminal when centroid moves > 3px
                moved = (prev_centroid is None or
                         abs(col - prev_centroid[0]) > 3 or
                         abs(row - prev_centroid[1]) > 3)
                if moved:
                    dcol = col - prev_centroid[0] if prev_centroid else 0
                    drow = row - prev_centroid[1] if prev_centroid else 0
                    print(f"  col={col:4d}  row={row:4d}  "
                          f"dcol={dcol:+4d}  drow={drow:+4d}  "
                          f"x={x:+.4f}  y={y:+.4f}", flush=True)
                    readings.append({"col": col, "row": row,
                                     "x": x, "y": y})
                    prev_centroid = (col, row)
            else:
                cv2.putText(out, f"no '{args.color}' detected",
                            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 80, 255), 2)

            cv2.imshow("Freedrive calibration — cam1", out)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            time.sleep(0.05)

    except KeyboardInterrupt:
        pass
    finally:
        print(f"\nTurning freedrive off: {cell.freedrive(False)}")
        cv2.destroyAllWindows()

    # --- summary ---
    if len(readings) < 2:
        print("Not enough readings for a summary.")
        return 0

    print("\n========= CALIBRATION SUMMARY =========")
    print(f"{'#':>3}  {'col':>5}  {'row':>5}  {'x':>8}  {'y':>8}")
    for i, r in enumerate(readings):
        print(f"{i:>3}  {r['col']:>5}  {r['row']:>5}  {r['x']:>+8.4f}  {r['y']:>+8.4f}")

    print()
    print("From the table above, identify:")
    print("  When you pushed +X (robot forward): did col or row change, and in which direction?")
    print("  When you pushed +Y (robot left):    did col or row change, and in which direction?")
    print()
    print("That tells us:")
    print("  robot +X → col changes by N px   → CAM axis for X = col or row, sign = ±1")
    print("  robot +Y → row changes by M px   → CAM axis for Y = col or row, sign = ±1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
