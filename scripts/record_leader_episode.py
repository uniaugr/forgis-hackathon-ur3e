"""Record one color-labeled grasp episode using an SO-101 leader."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sys

from cell_api import Cell, CellError

if not __package__:  # Support direct invocation from any working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.cell_config import read_cell_token
from utils.episode_recorder import EpisodeRecorder
from scripts.record_episode import move_to_grasp_home, select_grasp_name, select_grasp_outcome


def record_grasp(cell, leader, cfg, config_path, task):
    from utils.teleop_leader import teleop

    recorder = EpisodeRecorder(cell)
    if cell.jog_status().get("on") is not False:
        raise CellError("Turn off controller jogging before starting leader teleoperation.")
    if recorder.status()["recorder"]["recording"]:
        raise CellError("An episode is already recording.")

    move_to_grasp_home(cell)
    print(cell.gripper_open())
    with recorder.recording(task, select_outcome=select_grasp_outcome):
        teleop(cfg, False, config_path, cell, leader)
    move_to_grasp_home(cell)
    print(cell.gripper_open())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "teleop.json")
    parser.add_argument("--host", default=os.environ.get("CELL_HOST"), help="Override the configured cell address")
    parser.add_argument("--port", help="Override the SO-101 serial port")
    parser.add_argument("--leader-id", help="Select the leader's LeRobot calibration by name")
    parser.add_argument("--calibration", type=Path, help="Read this leader's LeRobot calibration JSON directly")
    parser.add_argument("--dry", action="store_true", help="Preview the mapping from zero joints using only the leader")
    args = parser.parse_args(argv)
    if not sys.stdin.isatty():
        parser.error("Run in an interactive terminal for the clutch and finish keys.")
    try:
        from utils.teleop_leader import CALIBRATION_DIR, Leader, LeaderError, teleop
    except ModuleNotFoundError as exc:
        if exc.name != "scservo_sdk":
            raise
        parser.error("Install the SO-101 dependency with uv sync --extra leader.")
    try:
        cfg = json.loads(args.config.read_text())
        for key in ("host", "port", "leader_id"):
            if value := getattr(args, key):
                cfg[key] = value
        calibration_path = args.calibration or CALIBRATION_DIR / f"{cfg['leader_id']}.json"
        calibration = json.loads(calibration_path.read_text())
        cell = None if args.dry else Cell(cfg["host"], read_cell_token())
        with closing(Leader(cfg["port"], calibration)) as leader:
            leader.read()
            if args.dry:
                teleop(cfg, True, args.config, None, leader)
            else:
                record_grasp(cell, leader, cfg, args.config, select_grasp_name())
    except (CellError, LeaderError, OSError, KeyError, ValueError) as exc:
        print(f"Leader recorder: {exc}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
