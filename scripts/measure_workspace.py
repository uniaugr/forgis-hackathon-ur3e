#!/usr/bin/env python3
"""Measure the cell's workspace box by hand, through the gateway (standalone version of the cell repo's
tools/measure_workspace.py: nothing to install beyond cell_api).

The arm goes into freedrive (it goes slack: SOMEONE MUST HOLD IT, and someone at the emergency stop). You guide the
tool to each corner of the area the robot must work in, low over the table and up high, and press Enter to record
the tool point (TCP). The box is the bounding box of the points, rounded to the cm toward the inside.

    # Uses the same CELL_HOST and key.txt / CELL_TOKEN as inference_episode.py
    .venv/bin/python scripts/measure_workspace.py --who "Your Name"

Writes config/workspace_box.json and config/workspace.yaml. workspace.yaml is what the organisers copy into
cells/UR3_1/workspace.yaml on the Jetson; workspace_box.json is for our own code's guard.
"""

import argparse
import datetime
import json
import math
import os
import sys
import time
from pathlib import Path

from cell_api import Cell, CellError, NoAnswer, Unreachable

if not __package__:  # Support direct invocation from any working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.cell_config import DEFAULT_HOST, read_cell_token
from utils.motion_primitives import GRASP_HOME_POSE

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR.parent / "config"
WARN_S = 3.0  # between the warning and the arm going slack


def inward(value: float, upper: bool) -> float:
    """To the cm, toward the inside of the box: it never takes in more than the points measured."""
    return (math.floor if upper else math.ceil)(round(value * 100, 6)) / 100


def main() -> int:
    ap = argparse.ArgumentParser(description="Measure TCP workspace limits by guiding the arm in freedrive.")
    ap.add_argument("--host", default=os.environ.get("CELL_HOST", DEFAULT_HOST))
    ap.add_argument("--port", type=int, default=5560)
    ap.add_argument("--who", default="<name>", help='your name, for the "measured:" line')
    args = ap.parse_args()
    if not sys.stdin.isatty():
        ap.error("Use an interactive terminal to measure the workspace")
    cell = Cell(args.host, read_cell_token(), port=args.port, timeout_s=10.0)
    state = cell.state()
    if state.get("mode") != "ready" or state.get("moving") is not False:
        raise CellError("The robot must be ready and stationary to measure the workspace.")
    start = [float(v) for v in state["tcp_pose"][:3]]
    print(f"the tool is now at x {start[0]:+.3f}  y {start[1]:+.3f}  z {start[2]:+.3f} m (kept in the box)")
    points = [tuple(start)]

    print(f"Support the arm and have someone at the emergency stop. Freedrive starts in {WARN_S:.0f} s after confirmation.")
    if input("Type go to start freedrive: ").strip() != "go":
        return 1
    time.sleep(WARN_S)
    try:
        print(f"freedrive: {cell.freedrive(True)}")
    except Unreachable:
        raise
    except (NoAnswer, KeyboardInterrupt):
        cell.freedrive(False)
        raise
    try:
        print("Guide the tool to the work area corners. Include Grasp Home inside the bounds.")
        print("Enter reads the tool point there, u undoes the last point, q then Enter ends.")
        while True:
            answer = input(f"[{len(points)} points] Enter: read here, u: undo, q: done > ").strip().lower()
            if answer == "q":
                break
            if answer == "u":
                if len(points) > 1:
                    print(f"  removed {points.pop()}")
                continue
            if answer:
                continue
            x, y, z = (float(v) for v in cell.state()["tcp_pose"][:3])
            points.append((x, y, z))
            print(f"  TCP at x {x:+.3f}  y {y:+.3f}  z {z:+.3f} m")
    finally:
        try:
            print(f"freedrive off: {cell.freedrive(False)}")
        except CellError as e:
            raise CellError(f"Cannot confirm freedrive off. Check the pendant. {e}") from e

    if len(points) < 3:
        print("fewer than 3 points (the start pose counts as one): no box")
        return 1
    low = [inward(min(p[i] for p in points), upper=False) for i in range(3)]
    high = [inward(max(p[i] for p in points), upper=True) for i in range(3)]
    if any(h <= lo for lo, h in zip(low, high)):
        print("a side of the box is empty (min >= max): measure again, farther apart", file=sys.stderr)
        return 1

    measured = f"{datetime.date.today()}, {args.who} (measure_workspace.py, {len(points)} points)"
    print(f"\n{len(points)} points: the box, m in the robot's base frame (to the cm, inward)")
    print(f"  min: [{low[0]:.2f}, {low[1]:.2f}, {low[2]:.2f}]")
    print(f"  max: [{high[0]:.2f}, {high[1]:.2f}, {high[2]:.2f}]")
    print(f"  size: {high[0]-low[0]:.2f} x {high[1]-low[1]:.2f} x {high[2]-low[2]:.2f} m")

    if not all(low[i] <= GRASP_HOME_POSE[i] <= high[i] for i in range(3)):
        print("The rounded bounds exclude Grasp Home. Inference will refuse this workspace.")
    if input("Save these limits to config/workspace_box.json and config/workspace.yaml? [y/N] ").strip().lower() != "y":
        return 1
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "workspace_box.json").write_text(
        json.dumps({"measured": measured, "min": low, "max": high, "points": points}, indent=2) + "\n"
    )
    yaml_text = (
        f"measured: {json.dumps(measured)}\n"
        f"min: [{low[0]:.2f}, {low[1]:.2f}, {low[2]:.2f}]\n"
        f"max: [{high[0]:.2f}, {high[1]:.2f}, {high[2]:.2f}]\n"
    )
    (OUT_DIR / "workspace.yaml").write_text(yaml_text)
    print(f"written: {OUT_DIR / 'workspace_box.json'}\n         {OUT_DIR / 'workspace.yaml'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (CellError, ValueError, OSError) as exc:
        sys.exit(str(exc))
    except (KeyboardInterrupt, EOFError):
        sys.exit(130)
