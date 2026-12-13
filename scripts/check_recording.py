"""Start a recorder-only test episode and press Enter to save it."""

import argparse
import os
from pathlib import Path
import sys

from cell_api import Cell, CellError

if not __package__:  # Support direct invocation from any working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.cell_config import DEFAULT_HOST, read_cell_token
from utils.episode_recorder import EpisodeRecorder, episode_task


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("CELL_HOST", DEFAULT_HOST))
    parser.add_argument("--task", type=episode_task, default="Stationary recorder test")
    args = parser.parse_args(argv)

    try:
        token = read_cell_token()
    except ValueError as exc:
        parser.error(str(exc))

    recorder = EpisodeRecorder(Cell(args.host, token))
    try:
        with recorder.recording(args.task):
            input("Recording is active. Press Enter to stop and save the test episode. ")
    except (KeyboardInterrupt, EOFError):
        return 130
    except CellError as exc:
        print(f"Recorder error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
