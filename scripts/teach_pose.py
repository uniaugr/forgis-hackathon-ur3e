"""Guide the UR3 by hand in freedrive and print a taught pose."""

import argparse
import os
from pathlib import Path
import sys

from cell_api import Cell, CellError, NoAnswer, Unreachable


def read_key() -> str:
    """Read one terminal key without requiring Enter."""
    if os.name == "nt":
        import msvcrt

        key = msvcrt.getwch()
        if key in ("\x00", "\xe0"):
            msvcrt.getwch()  # Consume the scan code for a special key.
            return ""
        return key

    import termios
    import tty

    fd = sys.stdin.fileno()
    settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd, termios.TCSANOW)
        key = os.read(fd, 1)
        if not key:
            raise EOFError
        return key.decode("latin-1")
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, settings)


def guide_arm(cell: Cell) -> None:
    print("Guide the arm by hand. Tap C to toggle the gripper or Enter to hold and capture the pose.", flush=True)
    open_next = None
    while True:
        key = read_key()
        if key in ("\r", "\n"):
            return
        if key in ("\x03", "\x04", "\x1a"):
            raise EOFError
        if key.lower() != "c":
            continue
        if open_next is None:
            gripper = cell.gripper_state()
            # A closed gripper can have a nonzero width when it holds a part.
            open_next = gripper["grip_detected"] or gripper["width"] <= 0.001
        print(cell.gripper_open() if open_next else cell.gripper_close(), flush=True)
        open_next = not open_next


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("CELL_HOST", "192.168.252.40"))
    parser.add_argument("--name", default="home", help="Name to print with the taught joint pose")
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

    if not sys.stdin.isatty():
        parser.error("Run this script in an interactive terminal.")

    cell = Cell(args.host, token)
    release = True
    try:
        try:
            print(cell.freedrive(True))
        except CellError as exc:
            release = isinstance(exc, NoAnswer) and not isinstance(exc, Unreachable)
            raise
        else:
            guide_arm(cell)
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
