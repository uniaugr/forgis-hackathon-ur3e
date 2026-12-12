import json
import tempfile
import unittest
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import cv2
import numpy as np

from scripts.collect_defect_pairs import PairCollector


def jpeg(value: int) -> bytes:
    ok, encoded = cv2.imencode(".jpg", np.full((16, 16), value, dtype=np.uint8))
    if not ok:
        raise RuntimeError("Could not create test JPEG")
    return encoded.tobytes()


class PairCollectorTest(unittest.TestCase):
    def test_gripper_dispatches_only_explicit_actions_while_idle(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            "os.environ", {"CELL_HOST": "127.0.0.1", "CELL_TOKEN": "test"}
        ), patch("cell_api.Cell") as cell:
            collector = PairCollector(Path(directory), demo=None)
            robot = cell.return_value
            with self.assertRaises(ValueError):
                collector.move_gripper("toggle")
            with collector.gripper_lock, self.assertRaises(BlockingIOError):
                collector.move_gripper("open")
            robot.gripper_state.return_value = {"busy": True}
            with self.assertRaises(BlockingIOError):
                collector.move_gripper("close")
            robot.gripper_open.assert_not_called()
            robot.gripper_close.assert_not_called()

            robot.gripper_state.return_value = {"busy": False}
            self.assertEqual(collector.move_gripper("open"), {"action": "open"})
            self.assertEqual(collector.move_gripper("close"), {"action": "close"})
            robot.gripper_open.assert_called_once_with()
            robot.gripper_close.assert_called_once_with()

    def test_camera_reads_overlap_and_save_the_original_views(self):
        head, wrist = jpeg(220), jpeg(30)
        barrier = Barrier(2)

        def image(camera):
            barrier.wait(timeout=3)
            return {"cam2": head, "cam1": wrist}[camera]

        with tempfile.TemporaryDirectory() as directory, patch.dict(
            "os.environ", {"CELL_HOST": "127.0.0.1", "CELL_TOKEN": "test"}
        ), patch("cell_api.Cell") as cell:
            cell.return_value.image.side_effect = image
            collector = PairCollector(Path(directory), demo=None)
            payload = {
                **collector.capture_pair(),
                "labels": {"defective": True, "validation": True},
            }
            with self.assertRaisesRegex(ValueError, "Choose one color"):
                collector.save(payload)
            self.assertEqual(collector.count(), 0)
            payload["labels"]["color"] = "black"
            result = collector.save(payload)
            pair = Path(result["path"])
            self.assertEqual((pair / "front.jpg").read_bytes(), head)
            self.assertEqual((pair / "back.jpg").read_bytes(), wrist)
            metadata = json.loads((pair / "metadata.json").read_text())
            self.assertRegex(pair.name, r"^[0-9]{8}-[0-9]{6}Z-[0-9a-f]{12}$")
            self.assertEqual(metadata["pair_id"], pair.name)
            self.assertEqual(metadata["condition"], "defective")
            self.assertEqual(metadata["split"], "validation")
            self.assertEqual(metadata["color"], "black")
            self.assertEqual(metadata["views"]["front"]["camera"], "cam2")
            self.assertEqual(metadata["views"]["back"]["camera"], "cam1")
            self.assertEqual(collector.save(payload)["count"], 1)

            payload = {
                **collector.capture_pair(),
                "labels": {"defective": False, "validation": False, "color": "blue"},
            }
            payload["views"]["back"]["camera"] = "cam2"
            with self.assertRaisesRegex(ValueError, "back view requires cam1"):
                collector.save(payload)
            self.assertEqual(collector.count(), 1)

            payload["views"]["back"]["camera"] = "cam1"
            second = Path(collector.save(payload)["path"])
            metadata = json.loads((second / "metadata.json").read_text())
            self.assertEqual(metadata["condition"], "good")
            self.assertEqual(metadata["split"], "unassigned")
            self.assertEqual(metadata["color"], "blue")


if __name__ == "__main__":
    unittest.main()
