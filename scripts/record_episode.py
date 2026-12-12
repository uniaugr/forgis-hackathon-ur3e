"""Control the cell's episode recorder without sending robot motion commands."""

import argparse
import json
import os
import sys

from cell_api import Cell, CellError

from cell_config import DEFAULT_HOST, read_cell_token
from episode_recorder import EpisodeRecorder, episode_task


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("CELL_HOST", DEFAULT_HOST))
    commands = parser.add_subparsers(dest="command", required=True)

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

    recorder = EpisodeRecorder(Cell(args.host, token))
    try:
        if args.command == "start":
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
