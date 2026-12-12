"""Reusable recording lifecycle for cell teleoperation sessions."""

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
import sys

from cell_api import Cell, CellError, NoAnswer, Unreachable


class EpisodeRecorder:
    """Manage SDK recording independently of the method driving the robot."""

    def __init__(self, cell: Cell) -> None:
        self._cell = cell

    def start(self, task: str) -> str:
        return self._cell.record_start(task)

    def stop(self, *, outcome: str | None = None, score: float | None = None) -> str:
        return self._cell.record_stop(keep=True, outcome=outcome, score=score)

    def status(self) -> dict:
        return self._cell.record_status()

    @contextmanager
    def recording(self, task: str) -> Iterator[str]:
        """Record while a teleoperator runs, then keep the episode for upload."""
        try:
            episode_id = self.start(task)
        except Unreachable:
            raise
        except (NoAnswer, KeyboardInterrupt):
            print("Recording start could not be confirmed. Check recorder status.", file=sys.stderr)
            raise

        completed = False
        try:
            print(f"Recording episode {episode_id}.")
            yield episode_id
            completed = True
        finally:
            try:
                # The gateway can stop an episode automatically. Avoid stopping a replacement.
                active = self.status()["recorder"]
                if active.get("recording") and active.get("episode") == episode_id:
                    print(self.stop())
                else:
                    print(f"Episode {episode_id} is no longer active. Check upload status.")
            except (CellError, KeyboardInterrupt) as exc:
                print(f"Could not finalize episode {episode_id}: {exc}. Check recorder status.", file=sys.stderr)
                if completed:
                    raise


def episode_task(value: str) -> str:
    task = value.strip()
    if not 1 <= len(task) <= 1000:
        raise argparse.ArgumentTypeError("the task must contain 1 to 1000 characters")
    return task
