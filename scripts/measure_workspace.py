#!/usr/bin/env python3
"""Guide the arm in freedrive to measure its workspace through the cell gateway.

    uv run --env-file .env python scripts/measure_workspace.py --who "Your Name"

The tool points are measured in the robot's base frame. The script writes the
inward-rounded bounding box to config/workspace_box.json and config/workspace.yaml.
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

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR.parent / "config"
WARN_S = 3.0


def inward(value: float, upper: bool) -> float:
    """To the cm, toward the inside of the box: it never takes in more than the points measured."""
    return (math.floor if upper else math.ceil)(round(value * 100, 6)) / 100


def collect_points(cell: Cell, points: list[tuple[float, float, float]]) -> bool:
    should_disable = True
    disabled = False
    try:
        try:
            reply = cell.freedrive(True)
        except CellError as error:
            # A lost reply can mean the gateway enabled freedrive. A refusal or an
            # unreachable gateway means this request did not enable it.
            should_disable = isinstance(error, NoAnswer) and not isinstance(error, Unreachable)
            raise
        print(f"Freedrive on: {reply}")
        print("Guide the tool to each corner of the work area, low over the table and up high.")
        while True:
            answer = input(f"[{len(points)} points] Enter to measure, u to undo, q to finish > ").strip().lower()
            if answer == "q":
                break
            if answer == "u" and len(points) > 1:
                print(f"  Removed {points.pop()}")
            elif not answer:
                x, y, z = (float(v) for v in cell.state()["tcp_pose"][:3])
                points.append((x, y, z))
                print(f"  TCP at x {x:+.3f}  y {y:+.3f}  z {z:+.3f} m")
    finally:
        if should_disable:
            try:
                print(f"Freedrive off: {cell.freedrive(False)}")
                disabled = True
            except (CellError, KeyboardInterrupt) as error:
                print(
                    "Could not confirm freedrive is off. Check the teach pendant and exit freedrive there.",
                    file=sys.stderr,
                )
                if isinstance(error, CellError):
                    print(error, file=sys.stderr)

    return disabled


def main() -> int:
    ap = argparse.ArgumentParser(description="Measure the robot workspace by guiding the arm in freedrive.")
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

    try:
        cell = Cell(args.host, args.token, port=args.port, timeout_s=10.0)
        state = cell.state()
        if state["mode"] != "ready" or state["moving"]:
            print(f"Start with the robot stationary and ready (current mode: {state['mode']}).", file=sys.stderr)
            return 1
        x, y, z = (float(v) for v in state["tcp_pose"][:3])
        points = [(x, y, z)]
        print(f"Starting TCP at x {x:+.3f}  y {y:+.3f}  z {z:+.3f} m (kept in the box)")

        answer = input(
            "Clear the area around the arm and have a second person at the emergency stop. "
            f"Type go to start freedrive in {WARN_S:.0f} seconds > "
        )
        if answer.strip().lower() != "go":
            print("Cancelled.")
            return 0
        time.sleep(WARN_S)
        if not collect_points(cell, points):
            return 1
    except (EOFError, KeyboardInterrupt):
        print("Measurement cancelled.", file=sys.stderr)
        return 1
    except CellError as error:
        print(f"Cell request failed: {error}", file=sys.stderr)
        return 1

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
