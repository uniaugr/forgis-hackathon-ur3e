#!/usr/bin/env python3
"""Empirical wrist-camera calibration: measure pixels/metre for cam1.

Moves the robot known distances in +X and +Y from Grasp Home, captures
images before and after, tracks the centroid shift of the detected object,
and prints the gain (m/px) and axis signs to paste into kitting_grasp_policy.py.

Usage
-----
    uv run python scripts/calibrate_wrist_cam.py --color blue
    uv run python scripts/calibrate_wrist_cam.py --color blue --step 0.015
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

WRIST_CAMERA   = "cam1"
LATERAL_SPEED  = 0.03

GRASP_HOME_POSE = (
    0.33629594110838296,
    -0.24467357155511107,
    0.14292717063398527,
    -0.9999647309123819,
    0.003289998373208821,
    -0.006248370527079646,
    0.004546505008043522,
)

COLOR_RANGES: dict[str, tuple[tuple, tuple]] = {
    "blue":  ((100,  80,  40), (130, 255, 255)),
    "black": ((  0,   0,   0), (180,  60,  70)),
    "beige": (( 10,  20, 140), ( 30,  90, 255)),
}
MIN_AREA_PX = 300


def detect_centroid(image: np.ndarray, color: str) -> tuple[float, float] | None:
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
    return M["m10"] / M["m00"], M["m01"] / M["m00"]


def show(image: np.ndarray, centroid: tuple | None, label: str) -> None:
    out = image.copy()
    h, w = out.shape[:2]
    cv2.line(out, (w // 2 - 20, h // 2), (w // 2 + 20, h // 2), (0, 255, 255), 1)
    cv2.line(out, (w // 2, h // 2 - 20), (w // 2, h // 2 + 20), (0, 255, 255), 1)
    if centroid:
        cx, cy = int(centroid[0]), int(centroid[1])
        cv2.circle(out, (cx, cy), 8, (0, 0, 255), -1)
        cv2.circle(out, (cx, cy), 8, (255, 255, 255), 2)
    cv2.putText(out, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("Wrist cam calibration", out)
    cv2.waitKey(800)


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
    parser.add_argument("--step",  type=float, default=0.020,
                        help="Robot step size in metres (default 20 mm)")
    args = parser.parse_args()

    if not args.token:
        parser.error("Missing CELL_TOKEN.")

    from cell_api import Cell, CellError
    cell = Cell(args.host, args.token, timeout_s=10.0)

    s = cell.state()
    if s["mode"] != "ready" or s["moving"]:
        print("Robot not ready.", file=sys.stderr)
        return 1

    step  = args.step
    color = args.color
    print(f"Calibrating with '{color}' target, step={step*1000:.0f} mm")
    print("Place the coloured part under the wrist camera, then press Enter...")
    input()

    print("Moving to Grasp Home...")
    cell.move_l(GRASP_HOME_POSE, speed=LATERAL_SPEED)

    x0, y0, z0 = GRASP_HOME_POSE[0], GRASP_HOME_POSE[1], GRASP_HOME_POSE[2]
    orient     = GRASP_HOME_POSE[3:]

    # --- baseline ---
    img0 = cell.image_array(WRIST_CAMERA)
    c0   = detect_centroid(img0, color)
    if c0 is None:
        print(f"No '{color}' object detected at Grasp Home. Abort.", file=sys.stderr)
        cv2.destroyAllWindows()
        return 1
    print(f"Baseline centroid: col={c0[0]:.1f}  row={c0[1]:.1f}")
    show(img0, c0, f"Baseline  col={c0[0]:.0f} row={c0[1]:.0f}")

    # ================================================================
    # X axis: move +step in robot X
    # ================================================================
    print(f"\n--- X-axis: moving +{step*1000:.0f} mm in robot X ---")
    cell.move_l((x0 + step, y0, z0) + orient, speed=LATERAL_SPEED)
    img_x = cell.image_array(WRIST_CAMERA)
    cx    = detect_centroid(img_x, color)
    show(img_x, cx,
         f"+X  col={cx[0]:.0f} row={cx[1]:.0f}" if cx else "+X  no detect")
    if cx is None:
        print("Lost object during X move. Try smaller --step or reposition.", file=sys.stderr)
        cell.move_l(GRASP_HOME_POSE, speed=LATERAL_SPEED)
        cv2.destroyAllWindows()
        return 1

    dcol_x = cx[0] - c0[0]
    drow_x = cx[1] - c0[1]
    print(f"  col shift: {dcol_x:+.1f} px   row shift: {drow_x:+.1f} px")
    cell.move_l(GRASP_HOME_POSE, speed=LATERAL_SPEED)

    # ================================================================
    # Y axis: move +step in robot Y
    # ================================================================
    print(f"\n--- Y-axis: moving +{step*1000:.0f} mm in robot Y ---")
    cell.move_l((x0, y0 + step, z0) + orient, speed=LATERAL_SPEED)
    img_y  = cell.image_array(WRIST_CAMERA)
    cy_det = detect_centroid(img_y, color)
    show(img_y, cy_det,
         f"+Y  col={cy_det[0]:.0f} row={cy_det[1]:.0f}" if cy_det else "+Y  no detect")
    if cy_det is None:
        print("Lost object during Y move.", file=sys.stderr)
        cell.move_l(GRASP_HOME_POSE, speed=LATERAL_SPEED)
        cv2.destroyAllWindows()
        return 1

    dcol_y = cy_det[0] - c0[0]
    drow_y = cy_det[1] - c0[1]
    print(f"  col shift: {dcol_y:+.1f} px   row shift: {drow_y:+.1f} px")
    cell.move_l(GRASP_HOME_POSE, speed=LATERAL_SPEED)

    # ================================================================
    # Results
    # ================================================================
    gain_x = step / abs(dcol_x) if abs(dcol_x) > 1 else None
    gain_y = step / abs(drow_y) if abs(drow_y) > 1 else None

    # Moving robot +X shifts object left in image (dcol negative) → CAM_COL_SIGN corrects
    # err_col positive (object right) + col_sign → move robot +X
    # col_sign = -sign(dcol_x): if robot +X → dcol negative, we need +1 to move +X
    cam_col_sign = -1 if dcol_x > 0 else +1
    cam_row_sign = -1 if drow_y > 0 else +1

    print("\n========= CALIBRATION RESULTS =========")
    print(f"Robot +X: col_shift={dcol_x:+.1f}px  row_shift={drow_x:+.1f}px")
    print(f"Robot +Y: col_shift={dcol_y:+.1f}px  row_shift={drow_y:+.1f}px")

    if gain_x:
        print(f"\nGain from X axis: {gain_x:.6f} m/px")
    if gain_y:
        print(f"Gain from Y axis: {gain_y:.6f} m/px")

    gain_avg = (
        (gain_x + gain_y) / 2 if (gain_x and gain_y)
        else gain_x or gain_y or 0.00015
    )

    print(f"\nCAM_COL_SIGN = {cam_col_sign:+d}")
    print(f"CAM_ROW_SIGN = {cam_row_sign:+d}")

    print("\n--- Paste into kitting_grasp_policy.py ---")
    print(f"DEFAULT_GAIN    = {gain_avg:.6f}")
    print(f"CAM_COL_SIGN    = {cam_col_sign:+d}")
    print(f"CAM_ROW_SIGN    = {cam_row_sign:+d}")
    print("------------------------------------------")

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
