#!/usr/bin/env python3
"""Vision-guided kitting grasp policy using wrist camera (cam1) visual servoing.

The wrist camera (cam1) moves with the gripper and always looks straight down.
No homography calibration is needed: the policy iteratively moves the TCP until
the detected object is centred in the wrist image, then descends and grasps.

Policy stages
-------------
  SEARCH   Move to Grasp Home, take wrist image, detect target
  SERVO    Repeatedly shift XY to centre the object in cam1 (closed loop)
  DESCEND  Lower at slow speed to grasp height
  GRASP    Close gripper, verify grip
  RETRACT  Lift to approach height, return home

Quick start
-----------
    # Grasp nearest object (any colour)
    uv run python scripts/kitting_grasp_policy.py

    # Grasp specific colour
    uv run python scripts/kitting_grasp_policy.py --color blue

    # Dry-run: detect and report without moving
    uv run python scripts/kitting_grasp_policy.py --dry-run

    # Tune the pixel-to-metre gain if the robot overshoots or undershoots
    uv run python scripts/kitting_grasp_policy.py --gain 0.00012 --color black
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Motion constants
# ---------------------------------------------------------------------------
APPROACH_Z      = 0.14    # m  — lateral move height (same as Grasp Home z)
GRASP_Z         = 0.030   # m  — final descent height before closing gripper
DESCEND_SPEED   = 0.015   # m/s — slow for safety
LATERAL_SPEED   = 0.04    # m/s — XY servo steps
JOINT_SPEED     = 0.4     # rad/s — joint moves (home/return)

# Visual servoing
DEFAULT_GAIN    = 0.00015  # m / pixel  (tune with --gain if overshooting)
CENTER_TOL_PX   = 30       # pixels — object is "centred enough" within this radius
MAX_SERVO_ITER  = 15       # safety cap on servo loop iterations
MAX_STEP_M      = 0.025    # m — maximum XY move per servo step

# Camera axes relative to robot XY — flip signs if the robot moves the wrong way
# +1 means image_col increases in same direction as robot +X, etc.
CAM_COL_SIGN    = +1       # col axis → robot X
CAM_ROW_SIGN    = -1       # row axis → robot Y (image rows increase downward)

WRIST_CAMERA    = "cam1"

# Grasp Home: tool pointing straight down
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

# Workspace safety bounds (robot base frame, metres)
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
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class Detection:
    color: str
    center_px: tuple[int, int]   # (col, row)
    area_px: float
    bbox: tuple[int, int, int, int]

@dataclass
class GraspResult:
    success: bool
    color: str
    grip_detected: bool = False
    servo_iterations: int = 0
    message: str = ""


# ---------------------------------------------------------------------------
# Object detection (colour-based, wrist cam)
# ---------------------------------------------------------------------------
class ObjectDetector:
    def detect(self, image: np.ndarray, color: Optional[str] = None) -> list[Detection]:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        candidates: list[Detection] = []
        targets = [color] if color else list(COLOR_RANGES)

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
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                x, y, w, h = cv2.boundingRect(cnt)
                candidates.append(Detection(col, (cx, cy), area, (x, y, w, h)))

        candidates.sort(key=lambda d: d.area_px, reverse=True)
        return candidates

    def annotate(self, image: np.ndarray, detections: list[Detection],
                 target_px: Optional[tuple[int, int]] = None) -> np.ndarray:
        out = image.copy()
        h, w = out.shape[:2]
        # crosshair at image centre
        cv2.line(out, (w // 2 - 20, h // 2), (w // 2 + 20, h // 2), (0, 255, 255), 1)
        cv2.line(out, (w // 2, h // 2 - 20), (w // 2, h // 2 + 20), (0, 255, 255), 1)
        bgr_map = {"blue": (200, 80, 0), "black": (80, 80, 80), "beige": (80, 200, 220)}
        for d in detections[:3]:
            bgr = bgr_map.get(d.color, (0, 220, 0))
            x, y, bw, bh = d.bbox
            cv2.rectangle(out, (x, y), (x + bw, y + bh), bgr, 2)
            cv2.circle(out, d.center_px, 5, bgr, -1)
            cv2.putText(out, f"{d.color}", (x, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, bgr, 2, cv2.LINE_AA)
        if target_px:
            cv2.drawMarker(out, target_px, (0, 255, 0),
                           cv2.MARKER_CROSS, 20, 2, cv2.LINE_AA)
        return out


# ---------------------------------------------------------------------------
# Grasp policy
# ---------------------------------------------------------------------------
class GraspPolicy:
    def __init__(self, cell, gain: float, dry_run: bool = False):
        self._cell = cell
        self._gain = gain
        self._dry_run = dry_run
        self._detector = ObjectDetector()

    # ------------------------------------------------------------------
    def run(self, target_color: Optional[str] = None) -> GraspResult:
        self._check_ready()
        self._open_gripper()
        self._go_to_grasp_home()

        # --- SEARCH ---
        print(f"\n[SEARCH] Capturing from {WRIST_CAMERA}...")
        image = self._cell.image_array(WRIST_CAMERA)
        detections = self._detector.detect(image, color=target_color)

        if not detections:
            msg = f"No {'(' + target_color + ') ' if target_color else ''}object detected from Grasp Home."
            print(f"[SEARCH] {msg}")
            return GraspResult(False, target_color or "unknown", message=msg)

        target = detections[0]
        print(f"[SEARCH] Found {target.color} at pixel {target.center_px}, area={target.area_px:.0f}px")

        self._show(image, detections, label="SEARCH")

        if self._dry_run:
            h, w = image.shape[:2]
            err_col = target.center_px[0] - w // 2
            err_row = target.center_px[1] - h // 2
            dx = CAM_COL_SIGN * err_col * self._gain
            dy = CAM_ROW_SIGN * err_row * self._gain
            msg = (f"[DRY-RUN] Would servo {target.color}: "
                   f"pixel error=({err_col},{err_row}), "
                   f"robot shift=({dx:.4f},{dy:.4f})m, "
                   f"then grasp at z={GRASP_Z:.3f}m")
            print(msg)
            return GraspResult(True, target.color, message=msg)

        # --- SERVO ---
        iters = self._servo_loop(target_color or target.color)

        # --- DESCEND → GRASP → RETRACT ---
        self._descend()
        grip = self._grasp()
        self._retract()
        self._go_to_grasp_home()

        result = GraspResult(
            success=grip,
            color=target.color,
            grip_detected=grip,
            servo_iterations=iters,
            message="Grip detected." if grip else "No grip — object may have slipped.",
        )
        print(f"\n[RESULT] {result.message}  (servo iterations: {iters})")
        return result

    # ------------------------------------------------------------------
    def _servo_loop(self, color: str) -> int:
        """Iteratively centre the object under the wrist camera."""
        print("\n[SERVO]  Starting visual servo loop...")
        state = self._cell.state()
        cur_x, cur_y = state["tcp_pose"][0], state["tcp_pose"][1]

        for i in range(1, MAX_SERVO_ITER + 1):
            image = self._cell.image_array(WRIST_CAMERA)
            h, w = image.shape[:2]
            detections = self._detector.detect(image, color=color)

            if not detections:
                print(f"[SERVO]  iter {i}: object lost — holding position")
                break

            det = detections[0]
            err_col = det.center_px[0] - w // 2
            err_row = det.center_px[1] - h // 2
            err_px = (err_col ** 2 + err_row ** 2) ** 0.5

            self._show(image, detections, label=f"SERVO {i}/{MAX_SERVO_ITER}  err={err_px:.0f}px")

            print(f"[SERVO]  iter {i}: pixel error={err_px:.1f}px  ({err_col:+d},{err_row:+d})")

            if err_px <= CENTER_TOL_PX:
                print(f"[SERVO]  Centred (error {err_px:.1f}px <= {CENTER_TOL_PX}px)")
                break

            # Compute XY correction in robot frame
            dx = CAM_COL_SIGN * err_col * self._gain
            dy = CAM_ROW_SIGN * err_row * self._gain

            # Clip step size for safety
            step = (dx ** 2 + dy ** 2) ** 0.5
            if step > MAX_STEP_M:
                scale = MAX_STEP_M / step
                dx, dy = dx * scale, dy * scale

            cur_x += dx
            cur_y += dy

            if not self._in_workspace(cur_x, cur_y):
                print(f"[SERVO]  Target ({cur_x:.3f},{cur_y:.3f}) outside workspace — stopping servo")
                break

            pose = (cur_x, cur_y, APPROACH_Z) + GRASP_HOME_POSE[3:]
            self._cell.move_l(pose, speed=LATERAL_SPEED)

        return i

    def _descend(self) -> None:
        state = self._cell.state()
        x, y = state["tcp_pose"][0], state["tcp_pose"][1]
        pose = (x, y, GRASP_Z) + GRASP_HOME_POSE[3:]
        print(f"[DESCEND] Lowering to z={GRASP_Z:.3f}m at ({x:.4f},{y:.4f})...")
        self._cell.move_l(pose, speed=DESCEND_SPEED)

    def _grasp(self) -> bool:
        print("[GRASP]  Closing gripper...")
        self._cell.gripper_close()
        gs = self._cell.gripper_state()
        grip = bool(gs.get("grip_detected", False))
        print(f"[GRASP]  Gripper: {gs}")
        return grip

    def _retract(self) -> None:
        state = self._cell.state()
        x, y = state["tcp_pose"][0], state["tcp_pose"][1]
        pose = (x, y, APPROACH_Z) + GRASP_HOME_POSE[3:]
        print(f"[RETRACT] Lifting to z={APPROACH_Z:.3f}m...")
        self._cell.move_l(pose, speed=DESCEND_SPEED)

    def _go_to_grasp_home(self) -> None:
        print("[HOME]   Moving to Grasp Home...")
        self._cell.move_l(GRASP_HOME_POSE, speed=LATERAL_SPEED)

    def _open_gripper(self) -> None:
        print("[INIT]   Opening gripper...")
        self._cell.gripper_open()

    def _check_ready(self) -> None:
        s = self._cell.state()
        if s["mode"] != "ready" or s["moving"]:
            raise RuntimeError(
                f"Robot not ready (mode={s['mode']}, moving={s['moving']}). "
                "Resolve e-stop or pending motion first."
            )

    @staticmethod
    def _in_workspace(x: float, y: float) -> bool:
        return (WORKSPACE["x"][0] <= x <= WORKSPACE["x"][1]
                and WORKSPACE["y"][0] <= y <= WORKSPACE["y"][1])

    @staticmethod
    def _show(image: np.ndarray, detections: list[Detection],
              label: str = "") -> None:
        out = ObjectDetector().annotate(image, detections)
        if label:
            cv2.putText(out, label, (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Kitting grasp — wrist cam1", out)
        cv2.waitKey(400)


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
    parser.add_argument("--color",   choices=list(COLOR_RANGES), default=None,
                        help="Only grasp this colour (default: largest detected object)")
    parser.add_argument("--gain",    type=float, default=DEFAULT_GAIN,
                        help=f"Pixel-to-metre servo gain (default: {DEFAULT_GAIN})")
    parser.add_argument("--dry-run", action="store_true",
                        help="Detect and report without moving the robot")
    parser.add_argument("--attempts", type=int, default=1,
                        help="Grasp attempts before giving up")
    args = parser.parse_args()

    if not args.token:
        parser.error("Missing CELL_TOKEN. Set it in .env or pass --token.")

    from cell_api import Cell, CellError
    cell = Cell(args.host, args.token, timeout_s=10.0)

    policy = GraspPolicy(cell, gain=args.gain, dry_run=args.dry_run)
    result = GraspResult(False, "unknown")

    try:
        for attempt in range(1, args.attempts + 1):
            if args.attempts > 1:
                print(f"\n=== Attempt {attempt}/{args.attempts} ===")
            result = policy.run(target_color=args.color)
            if result.grip_detected:
                break
            if attempt < args.attempts:
                print("Retrying in 1s...")
                time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nInterrupted — stopping robot.")
        try:
            cell.stop()
        except Exception:
            pass
        cv2.destroyAllWindows()
        return 130
    except (CellError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        cv2.destroyAllWindows()
        return 1

    cv2.destroyAllWindows()
    return 0 if result.grip_detected else 1


if __name__ == "__main__":
    sys.exit(main())
