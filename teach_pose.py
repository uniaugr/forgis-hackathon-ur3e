"""Guide the UR3 by hand in freedrive and print a taught pose."""

import argparse
import os
from pathlib import Path
import sys

from cell_api import Cell, CellError, NoAnswer, Unreachable


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("CELL_HOST", "192.168.252.40"))
    parser.add_argument("--name", default="home", help="Name to print with the taught joint pose")
    args = parser.parse_args()

    token = os.environ.get("CELL_TOKEN", "").strip()
    if not token:
        token_file = Path(__file__).resolve().parent.parent / "key.txt"
        try:
            token = token_file.read_text(encoding="utf-8").strip()
        except OSError:
            parser.error(f"Set CELL_TOKEN or provide a readable token file at {token_file}.")
        if not token:
            parser.error(f"Token file is empty: {token_file}")

    if not sys.stdin.isatty():
        parser.error("Run this script in an interactive terminal.")

    cell = Cell(args.host, token)
    release = True
    try:
        try:
            print(cell.freedrive(True))
            input("Guide the arm to the desired pose, then press Enter to hold and capture it. ")
        except CellError as exc:
            release = isinstance(exc, NoAnswer) and not isinstance(exc, Unreachable)
            raise
        finally:
            if release:
                try:
                    print(cell.freedrive(False))
                except CellError as exc:
                    raise CellError(f"Could not confirm freedrive is off: {exc}") from exc

        state = cell.state()
    except (KeyboardInterrupt, EOFError):
        print("\nPose capture cancelled.", file=sys.stderr)
        return 1
    except CellError as exc:
        print(exc, file=sys.stderr)
        return 1

    if state["moving"]:
        print("The robot still reports motion. Wait for it to settle before capturing a pose.", file=sys.stderr)
        return 1

    print(f"\nJoint pose for MotionPrimitives (radians):\n{args.name!r}: {state['position']!r}")
    print(f"\nTCP pose in base frame [x, y, z, qx, qy, qz, qw]:\n{state['tcp_pose']!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
