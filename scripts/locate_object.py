#!/usr/bin/env python3
"""Locate a coloured terminal block and position the gripper exactly above it.

Uses the wrist camera (cam1) for visual servoing: iteratively shifts the robot's
XY until the detected object is centred in the wrist image. No descent or grasp —
just the locate-and-centre step. The robot holds position above the piece until
Ctrl-C is pressed.

Stages
------
  SEARCH   Move to Grasp Home, capture wrist image, detect target
  SERVO    Shift XY until object is centred in cam1 (closed loop)
  HOLD     Print final TCP pose and pixel error, hold position

Usage
-----
    uv run python scripts/locate_object.py --color blue
    uv run python scripts/locate_object.py --color black
    uv run python scripts/locate_object.py          # largest detected object
    uv run python scripts/locate_object.py --color blue --dry-run
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from math import dist, hypot
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Motion constants
# ---------------------------------------------------------------------------
APPROACH_Z      = 0.14     # m — stay at this height throughout
LATERAL_SPEED   = 0.03     # m/s — slow for stability
JOINT_SPEED     = 0.4      # rad/s — joint move to home

# Visual servoing
DEFAULT_GAIN    = 0.00015  # m / pixel
SERVO_DAMPING   = 0.5      # fraction of correction applied per step (prevents overshoot)
MAX_STEP_M      = 0.012    # m — 12 mm max per servo step
CENTER_TOL_PX   = 25       # px — object is "centred" within this radius
MAX_SERVO_ITER  = 40       # max servo iterations
STABILITY_PX    = 20       # px — max centroid jump between frames before skipping move
ROI_MARGIN      = 120      # px — search within this margin around last known position

# Camera axis signs relative to robot XY
# CAM_COL_SIGN: robot +X moves object LEFT in image → sign = +1 (move +X to correct +col error)
# CAM_ROW_SIGN: robot +Y moves object DOWN in image → sign = +1 (move +Y to correct +row error)
CAM_COL_SIGN    = +1
CAM_ROW_SIGN    = +1       # fixed from -1: prior run showed row error worsened with -1

WRIST_CAMERA    = "cam1"

GRASP_HOME_POSE = (
    0.33629594110838296,
    -0.24467357155511107,
    0.14292717063398527,
    -0.9999647309123819,
    0.003289998373208821,
    -0.006248370527079646,
    0.004546505008043522,
)
HOME_JOINTS = (
    -1.4977582136737269,
    -1.6436947027789515,
    -1.190376106892721,
    -1.8033879438983362,
    1.577185034751892,
    -0.07400256792177373,
)

WORKSPACE = {
    "x": (0.15, 0.50),
    "y": (-0.42, -0.08),
}

# ---------------------------------------------------------------------------
# HSV colour ranges  (hue 0-179, sat 0-255, val 0-255)
# ---------------------------------------------------------------------------
COLOR_RANGES: dict[str, tuple[tuple, tuple]] = {
    "blue":  ((100,  80,  40), (130, 255, 255)),
    "black": ((  0,   0,   0), (180,  60,  70)),
    "beige": (( 10,  20, 140), ( 30,  90, 255)),
}
MIN_AREA_PX = 300


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------
def detect_largest(image: np.ndarray, color: Optional[str],
                   roi: Optional[tuple] = None) -> Optional[tuple]:
    """Return ((cx,cy), area, color_name) of the largest matching blob, or None.

    roi: (cx, cy) of last known position — search is restricted to a
    ROI_MARGIN-pixel window around it to prevent jumping to distant blobs.
    """
    h, w = image.shape[:2]
    if roi is not None:
        rx, ry = roi
        x1 = max(0, rx - ROI_MARGIN)
        y1 = max(0, ry - ROI_MARGIN)
        x2 = min(w, rx + ROI_MARGIN)
        y2 = min(h, ry + ROI_MARGIN)
        search = image[y1:y2, x1:x2]
        offset = (x1, y1)
    else:
        search = image
        offset = (0, 0)

    hsv = cv2.cvtColor(search, cv2.COLOR_BGR2HSV)
    targets = [color] if color else list(COLOR_RANGES)
    best = None

    for col in targets:
        lo, hi = COLOR_RANGES[col]
        mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_AREA_PX:
                continue
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"]) + offset[0]
            cy = int(M["m01"] / M["m00"]) + offset[1]
            if best is None or area > best[1]:
                best = ((cx, cy), area, col)

    if best is None:
        return None
    return best   # ((cx, cy), area, color_name)


def annotate(image: np.ndarray, center: tuple, label: str = "") -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    # crosshair at image centre
    cv2.line(out, (w // 2 - 25, h // 2), (w // 2 + 25, h // 2), (0, 255, 255), 1)
    cv2.line(out, (w // 2, h // 2 - 25), (w // 2, h // 2 + 25), (0, 255, 255), 1)
    if center:
        cv2.circle(out, center, 8, (0, 0, 255), -1)
        cv2.circle(out, center, 8, (255, 255, 255), 2)
        cv2.line(out, (w // 2, h // 2), center, (0, 200, 0), 1)
    if label:
        cv2.putText(out, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return out


def show(image: np.ndarray, center: Optional[tuple], label: str = "") -> None:
    cv2.imshow("Locate object — wrist cam1", annotate(image, center, label))
    cv2.waitKey(400)


# ---------------------------------------------------------------------------
# Servo loop
# ---------------------------------------------------------------------------
def servo_to_centre(cell, color: Optional[str], gain: float, dry_run: bool) -> dict:
    """Move XY until the object is centred in the wrist camera. Returns result dict."""
    s = cell.state()
    if s["mode"] != "ready" or s["moving"]:
        raise RuntimeError(f"Robot not ready (mode={s['mode']}, moving={s['moving']})")

    # --- move to Grasp Home ---
    print("[HOME]   Moving to Grasp Home...")
    cell.move_l(GRASP_HOME_POSE, speed=LATERAL_SPEED)

    # --- SEARCH ---
    print(f"\n[SEARCH] Capturing from {WRIST_CAMERA}...")
    image = cell.image_array(WRIST_CAMERA)
    result = detect_largest(image, color)

    if result is None:
        label = color or "any"
        print(f"[SEARCH] No '{label}' object detected at Grasp Home.")
        show(image, None, "SEARCH — nothing found")
        return {"success": False, "message": f"No {label} object detected."}

    center, area, detected_color = result
    h, w = image.shape[:2]
    err_col = center[0] - w // 2
    err_row = center[1] - h // 2
    err_px  = hypot(err_col, err_row)
    print(f"[SEARCH] Found '{detected_color}' at pixel {center}, area={area:.0f}px, error={err_px:.1f}px")
    show(image, center, f"SEARCH  err={err_px:.0f}px")

    if dry_run:
        dx = CAM_COL_SIGN * err_col * gain * SERVO_DAMPING
        dy = CAM_ROW_SIGN * err_row * gain * SERVO_DAMPING
        msg = (f"[DRY-RUN] Would move: dx={dx:.4f}m  dy={dy:.4f}m  "
               f"pixel_error=({err_col:+d},{err_row:+d})")
        print(msg)
        return {"success": True, "dry_run": True, "color": detected_color,
                "pixel_error_px": err_px, "message": msg}

    # --- SERVO ---
    print("\n[SERVO]  Starting visual servo loop...")
    state = cell.state()
    cur_x = state["tcp_pose"][0]
    cur_y = state["tcp_pose"][1]
    orient = GRASP_HOME_POSE[3:]

    prev_center = None
    roi_center  = center     # ROI anchored to first detection, updated each valid read
    final_err = err_px
    centred = False

    for i in range(1, MAX_SERVO_ITER + 1):
        image = cell.image_array(WRIST_CAMERA)
        h, w = image.shape[:2]
        result = detect_largest(image, detected_color, roi=roi_center)

        if result is None:
            # ROI may have drifted — fall back to full-frame search once
            result = detect_largest(image, detected_color, roi=None)
            if result is None:
                print(f"[SERVO]  iter {i}: object lost — holding position")
                show(image, None, f"SERVO {i} — lost")
                break
            print(f"[SERVO]  iter {i}: recovered object via full-frame search")

        center, area, _ = result
        roi_center = center  # keep ROI centred on latest valid detection

        # stability check: skip move if blob jumped
        if prev_center is not None:
            jump = dist(center, prev_center)
            if jump > STABILITY_PX:
                print(f"[SERVO]  iter {i}: blob jumped {jump:.0f}px — re-reading")
                prev_center = center
                continue

        prev_center = center
        err_col = center[0] - w // 2
        err_row = center[1] - h // 2
        err_px  = hypot(err_col, err_row)
        final_err = err_px

        show(image, center, f"SERVO {i}/{MAX_SERVO_ITER}  err={err_px:.0f}px")
        print(f"[SERVO]  iter {i}: error={err_px:.1f}px  ({err_col:+d},{err_row:+d})")

        if err_px <= CENTER_TOL_PX:
            print(f"[SERVO]  Centred (error {err_px:.1f}px <= {CENTER_TOL_PX}px)")
            centred = True
            break

        # compute correction with damping
        dx = CAM_COL_SIGN * err_col * gain * SERVO_DAMPING
        dy = CAM_ROW_SIGN * err_row * gain * SERVO_DAMPING

        # clip to max step
        step = hypot(dx, dy)
        if step > MAX_STEP_M:
            scale = MAX_STEP_M / step
            dx, dy = dx * scale, dy * scale

        cur_x += dx
        cur_y += dy

        if not (WORKSPACE["x"][0] <= cur_x <= WORKSPACE["x"][1]
                and WORKSPACE["y"][0] <= cur_y <= WORKSPACE["y"][1]):
            print(f"[SERVO]  ({cur_x:.3f},{cur_y:.3f}) outside workspace — stopping")
            break

        cell.move_l((cur_x, cur_y, APPROACH_Z) + orient, speed=LATERAL_SPEED)

    # --- HOLD ---
    final_state = cell.state()
    fx, fy, fz = final_state["tcp_pose"][:3]
    print(f"\n[{'LOCATED' if centred else 'PARTIAL'}] '{detected_color}' object approach complete.")
    print(f"  TCP pose    : x={fx:.4f}  y={fy:.4f}  z={fz:.4f} m")
    print(f"  Pixel error : {final_err:.1f}px  (threshold {CENTER_TOL_PX}px)")
    if centred:
        print("  Robot is directly above the piece. Press Ctrl-C to release.")
    else:
        print(f"  Not fully centred after {MAX_SERVO_ITER} iterations.")

    return {
        "success": centred,
        "color": detected_color,
        "tcp_pose": final_state["tcp_pose"],
        "pixel_error_px": final_err,
        "message": "Centred." if centred else f"Not centred after {MAX_SERVO_ITER} iters.",
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> int:
    load_dotenv(ROOT / ".env")

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--host",    default=os.environ.get("CELL_HOST", "192.168.252.40"))
    parser.add_argument("--token",   default=os.environ.get("CELL_TOKEN"))
    parser.add_argument("--color",   choices=list(COLOR_RANGES), default=None)
    parser.add_argument("--gain",    type=float, default=DEFAULT_GAIN)
    parser.add_argument("--dry-run", action="store_true",
                        help="Detect and report without moving the robot")
    args = parser.parse_args()

    if not args.token:
        parser.error("Missing CELL_TOKEN. Set it in .env or pass --token.")

    from cell_api import Cell, CellError
    cell = Cell(args.host, args.token, timeout_s=10.0)

    try:
        result = servo_to_centre(cell, args.color, gain=args.gain, dry_run=args.dry_run)
        if result.get("success") and not result.get("dry_run"):
            # hold position until Ctrl-C
            try:
                while True:
                    time.sleep(0.5)
                    cv2.waitKey(1)
            except KeyboardInterrupt:
                print("\nReleasing hold.")
    except KeyboardInterrupt:
        print("\nInterrupted — stopping robot.")
        try:
            cell.stop()
        except Exception:
            pass
    except (CellError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        cv2.destroyAllWindows()
        return 1

    cv2.destroyAllWindows()
    return 0 if result.get("success") else 1


if __name__ == "__main__":
    sys.exit(main())
