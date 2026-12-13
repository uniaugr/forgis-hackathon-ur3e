"""Test a joint move from the current UR3 pose to taught Home."""

import argparse
import os
import math
from pathlib import Path
import sys

from cell_api import Cell, CellError

if not __package__:  # Support direct invocation from any working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.ur_ik import JOINT_NAMES, taught_target
from utils.motion_primitives import HOME_JOINTS, MotionPrimitives


TEST_SPEED = 0.5  # rad/s
HOME_TOLERANCE = 0.01  # rad per joint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("CELL_HOST", "192.168.252.40"))
    parser.add_argument("--check", action="store_true", help="Show the live Home target without moving")
    args = parser.parse_args()

    token = os.environ.get("CELL_TOKEN", "").strip()
    if not token:
        token_file = Path(__file__).resolve().parents[2] / "key.txt"
        try:
            token = token_file.read_text(encoding="utf-8").strip()
        except OSError:
            parser.error(f"Set CELL_TOKEN or provide a readable token file at {token_file}.")
        if not token:
            parser.error(f"Token file is empty: {token_file}")

    cell = Cell(args.host, token)
    try:
        caps = cell.capabilities()
        if caps["joint_names"] != JOINT_NAMES or "move_j" not in caps["commands"]:
            raise ValueError("Expected UR3 joint order and MoveJ support")
        start = cell.state()
        if start["mode"] != "ready" or start["moving"]:
            print("The move requires the robot to be ready and stationary.", file=sys.stderr)
            return 1

        home = taught_target("start -> home", HOME_JOINTS, start["position"],
                             caps["joint_min"], caps["joint_max"]).tolist()
        print(f"Current joints (rad): {start['position']}")
        print(f"Home joints (rad):    {home}")
        print(f"Joint speed: {TEST_SPEED:g} rad/s")
        print(f"Wrist 3 travel: {math.degrees(home[5] - start['position'][5]):+.2f} degrees")
        if args.check:
            return 0
        try:
            print(MotionPrimitives(cell, {"home": home}).home(speed=TEST_SPEED))
        except KeyboardInterrupt:
            print(f"\nStop requested: {cell.stop()}")
            return 130

        end = cell.state()
    except KeyboardInterrupt:
        print("\nTest interrupted.", file=sys.stderr)
        return 130
    except (CellError, ValueError) as exc:
        print(f"Cell error: {exc}", file=sys.stderr)
        return 1

    errors = [abs(actual - target)
              for actual, target in zip(end["position"], home, strict=True)]
    maximum_error = max(errors)
    print(f"Final joints (rad): {end['position']}")
    print(f"Maximum joint error: {maximum_error:.6f} rad")
    if end["moving"] or not all(error <= HOME_TOLERANCE for error in errors):
        print("The final state did not verify Home.", file=sys.stderr)
        return 1
    print("Home verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
