#!/usr/bin/env python3
"""Measure the cell's workspace box by hand, through the gateway (standalone version of the cell repo's
tools/measure_workspace.py: nothing to install beyond cell_api).

The arm goes into freedrive (it goes slack: SOMEONE MUST HOLD IT, and someone at the emergency stop). You guide the
tool to each corner of the area the robot must work in, low over the table and up high, and press Enter to record
the tool point (TCP). The box is the bounding box of the points, rounded to the cm toward the inside.

    export CELL_TOKEN=...            # and CELL_HOST=192.168.252.40, or pass --host
    uv run python scripts/measure_workspace.py --who "Your Name"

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

from cell_api import Cell, CellError

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR.parent / "config"
WARN_S = 3.0  # between the warning and the arm going slack


def inward(value: float, upper: bool) -> float:
    """To the cm, toward the inside of the box: it never takes in more than the points measured."""
    return (math.floor if upper else math.ceil)(round(value * 100, 6)) / 100


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("CELL_HOST"), help="default: $CELL_HOST")
    ap.add_argument("--port", type=int, default=5560)
    ap.add_argument("--token", default=os.environ.get("CELL_TOKEN"))
    ap.add_argument("--who", default="<name>", help='your name, for the "measured:" line')
    args = ap.parse_args()
    if not args.host:
        print("no host: export CELL_HOST or pass --host", file=sys.stderr)
        return 2
    if not args.token:
        print("no token: export CELL_TOKEN or pass --token", file=sys.stderr)
        return 2

    cell = Cell(args.host, args.token, port=args.port, timeout_s=10.0)
    print(f"{args.host}: {cell.capabilities().get('robot', '?')}, mode {cell.state()['mode']}")
    start = [float(v) for v in cell.state()["tcp_pose"][:3]]
    print(f"the tool is now at x {start[0]:+.3f}  y {start[1]:+.3f}  z {start[2]:+.3f} m (kept in the box)")
    points = [tuple(start)]

    input(
        f"Someone holds the arm and someone is at the emergency stop? Enter: freedrive on in {WARN_S:.0f} s "
        "(the arm goes slack). "
    )
    time.sleep(WARN_S)
    try:
        print(f"freedrive: {cell.freedrive(True)}")
    except CellError as e:
        print(f"freedrive refused: {e}", file=sys.stderr)
        return 1
    try:
        print("Guide the tool to each corner of the work area, low over the table and up high.")
        print("Enter reads the tool point there, u undoes the last point, q then Enter ends.")
        while True:
            answer = input(f"[{len(points)} points] Enter: read here, u: undo, q: done > ").strip().lower()
            if answer == "q":
                break
            if answer == "u":
                if len(points) > 1:
                    print(f"  removed {points.pop()}")
                continue
            x, y, z = (float(v) for v in cell.state()["tcp_pose"][:3])
            points.append((x, y, z))
            print(f"  TCP at x {x:+.3f}  y {y:+.3f}  z {z:+.3f} m")
    finally:
        try:
            print(f"freedrive off: {cell.freedrive(False)}")
        except CellError as e:
            print(f"freedrive off refused: {e}: take the arm out of freedrive on the pendant", file=sys.stderr)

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

    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "workspace_box.json").write_text(
        json.dumps({"measured": measured, "min": low, "max": high, "points": points}, indent=2) + "\n"
    )
    yaml_text = (
        f'measured: "{measured}"\n'
        f"min: [{low[0]:.2f}, {low[1]:.2f}, {low[2]:.2f}]\n"
        f"max: [{high[0]:.2f}, {high[1]:.2f}, {high[2]:.2f}]\n"
    )
    (OUT_DIR / "workspace.yaml").write_text(yaml_text)
    print(f"written: {OUT_DIR / 'workspace_box.json'}\n         {OUT_DIR / 'workspace.yaml'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
