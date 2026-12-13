"""Reusable recording lifecycle for cell teleoperation sessions."""

import argparse
from collections.abc import Callable, Iterator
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
    def recording(self, task: str, *, select_outcome: Callable[[], str] | None = None) -> Iterator[str]:
        """Record while a teleoperator runs, then keep the episode for upload."""
        try:
            episode_id = self.start(task)
        except Unreachable:
            raise
        except (NoAnswer, KeyboardInterrupt):
            print("Recording start could not be confirmed. Check recorder status.", file=sys.stderr)
            raise

        outcome = None
        completed = False
        try:
            print(f"Episode task: {task}")
            print(f"Recording episode {episode_id}.")
            yield episode_id
            if select_outcome is not None:
                outcome = select_outcome()
            completed = True
        finally:
            try:
                # The gateway can stop an episode automatically. Avoid stopping a replacement.
                active = self.status()["recorder"]
                if active.get("recording") and active.get("episode") == episode_id:
                    print(self.stop(outcome=outcome))
                elif outcome is not None:
                    raise CellError(f"Episode {episode_id} ended before its outcome could be saved.")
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
