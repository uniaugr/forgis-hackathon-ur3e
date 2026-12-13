"""Record demonstrations and queue them for upload to Forgis cloud storage."""

import argparse
import json
import os
from pathlib import Path
import sys

from cell_api import Cell, CellError, NoAnswer, Unreachable

if not __package__:  # Support direct invocation from any working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.cell_config import DEFAULT_HOST, read_cell_token
from utils.episode_recorder import EpisodeRecorder, episode_task
from utils.motion_primitives import MotionPrimitives, at_grasp_home


def move_to_grasp_home(cell: Cell) -> None:
    state = cell.state()
    if state.get("mode") != "ready" or state.get("moving") is not False:
        raise CellError("The robot must be ready and stationary to move to Grasp Home.")
    if at_grasp_home(state.get("tcp_pose") or ()):
        print("Already at Grasp Home.")
        return

    print("Moving to Grasp Home at 0.05 m/s.")
    try:
        print(MotionPrimitives(cell).grasp_home())
    except KeyboardInterrupt:
        print(f"Stop requested: {cell.stop()}")
        raise
    state = cell.state()
    if state.get("moving") is not False or not at_grasp_home(state.get("tcp_pose") or ()):
        raise CellError("The cell did not verify a stationary Grasp Home TCP pose.")
    print("Grasp Home verified.")


def select_grasp_name() -> str:
    names = {"1": "blue", "2": "black", "3": "brown"}
    while True:
        choice = input("Episode name [1=blue, 2=black, 3=brown]: ").strip()
        if choice in names:
            return names[choice]
        print("Enter 1, 2, or 3.")


def select_grasp_outcome() -> str:
    print("Check the straight-line path back to Grasp Home before submitting the outcome.")
    print("After saving, the arm will return to Grasp Home and open the gripper there.")
    while True:
        outcome = input("Grasp outcome [0=fail, 1=success]: ").strip()
        if outcome == "1":
            return "success"
        if outcome == "0":
            return "failure"
        print("Enter 0 or 1.")


def native_jog(cell: Cell) -> None:
    stop_jogging = True
    try:
        try:
            print(cell.jog_start())
        except CellError as exc:
            stop_jogging = isinstance(exc, NoAnswer) and not isinstance(exc, Unreachable)
            raise
        input("Jogging is enabled. Press Enter on this laptop to finish the grasp. ")
    finally:
        if stop_jogging:
            try:
                print(cell.jog_stop())
            except CellError as exc:
                raise CellError(f"Could not confirm jogging stopped: {exc}") from exc


def record_jogging(cell: Cell, recorder: EpisodeRecorder, name: str, *,
                   custom_connection: tuple[str, str] | None = None) -> None:
    jog = cell.jog_status()
    if jog.get("on"):
        raise CellError("Jogging is already active. End that session before starting a recorded one.")
    if custom_connection is None and not jog.get("device"):
        raise CellError("No supported controller detected on the cell computer.")

    if recorder.status()["recorder"].get("recording"):
        raise CellError("An episode is already recording. End it before starting a grasp.")
    if custom_connection is not None:
        try:
            from scripts.gamepad_teleop import JogControls, open_pad, teleop
        except ModuleNotFoundError as exc:
            if exc.name != "pygame":
                raise
            raise CellError("Custom controls need pygame. Use venv/bin/python scripts/record_episode.py jog --custom") from exc
        if "servo" not in cell.capabilities()["commands"]:
            raise CellError("Custom controls require servo support.")
        pad = open_pad()

    move_to_grasp_home(cell)
    print(f"Gripper open at Grasp Home: {cell.gripper_open()}")

    session = recorder.recording(name, select_outcome=select_grasp_outcome)
    if custom_connection is not None:
        controls = JogControls()
        teleop(pad, *custom_connection, recording=session, controls=controls)
    else:
        with session:
            native_jog(cell)

    move_to_grasp_home(cell)
    print(f"Gripper open at Grasp Home: {cell.gripper_open()}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("CELL_HOST", DEFAULT_HOST))
    commands = parser.add_subparsers(dest="command", required=True)

    gamepad = commands.add_parser("gamepad", help="Record one gamepad session and queue it for upload")
    gamepad.add_argument("task", type=episode_task, help="Language instruction for the demonstration")

    jog = commands.add_parser("jog", help="Record a grasp and return to Grasp Home")
    jog.add_argument("--custom", action="store_true",
                     help="Laptop pad, no deadman. Left stick XY, RT up, LT down, A speed, B grip, Enter to finish")

    start = commands.add_parser("start", help="Start capturing both cameras and robot sensors")
    start.add_argument("task", type=episode_task, help="Language instruction for the demonstration")

    stop = commands.add_parser("stop", help="End the episode and queue it for upload")
    stop.add_argument("--outcome", choices=("success", "failure"))
    stop.add_argument("--score", type=float, help="Optional score between 0 and 1")

    commands.add_parser("status", help="Show recording and upload status")
    commands.add_parser("urls", help="Print Google Cloud URLs for completed uploads")
    args = parser.parse_args(argv)

    if args.command == "stop" and args.score is not None and not 0 <= args.score <= 1:
        parser.error("The score must be between 0 and 1.")

    try:
        token = read_cell_token()
    except ValueError as exc:
        parser.error(str(exc))

    cell = Cell(args.host, token)
    recorder = EpisodeRecorder(cell)
    try:
        if args.command == "gamepad":
            from scripts.gamepad_teleop import open_pad, teleop

            teleop(open_pad(), args.host, token, recording=recorder.recording(args.task))
        elif args.command == "jog":
            connection = (args.host, token) if args.custom else None
            record_jogging(cell, recorder, select_grasp_name(), custom_connection=connection)
        elif args.command == "start":
            print(recorder.start(args.task))
        elif args.command == "stop":
            print(recorder.stop(outcome=args.outcome, score=args.score))
        else:
            status = recorder.status()
            if args.command == "status":
                print(json.dumps(status, indent=2))
            else:
                uploads = status["uploads"]
                if not uploads["uploaded"]:
                    print("No completed uploads reported. Check status for pending uploads.", file=sys.stderr)
                    return 0
                store = uploads["store"].split()[-1].rstrip("/")
                for episode in uploads["uploaded"]:
                    print(f"{store}/{episode['path'].lstrip('/')}")
    except CellError as exc:
        print(f"Recorder error: {exc}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
