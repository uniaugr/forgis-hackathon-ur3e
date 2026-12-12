import json
import tempfile
import unittest
from pathlib import Path
from threading import Barrier
from unittest.mock import patch
from uuid import uuid4

import cv2
import numpy as np

from scripts.collect_defect_pairs import PairCollector


def jpeg(value: int) -> bytes:
    ok, encoded = cv2.imencode(".jpg", np.full((16, 16), value, dtype=np.uint8))
    if not ok:
        raise RuntimeError("Could not create test JPEG")
    return encoded.tobytes()


class PairCollectorTest(unittest.TestCase):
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
                "pair_id": str(uuid4()),
                "labels": {
                    "piece_id": "RS-01",
                    "session": "test",
                    "geometry": "rs_pro_878_7496",
                    "color": "blue",
                    "condition": "good",
                    "split": "unassigned",
                },
                "views": collector.capture_pair(),
            }
            result = collector.save(payload)
            pair = Path(result["path"])
            self.assertEqual((pair / "front.jpg").read_bytes(), head)
            self.assertEqual((pair / "back.jpg").read_bytes(), wrist)
            metadata = json.loads((pair / "metadata.json").read_text())
            self.assertEqual(metadata["views"]["front"]["camera"], "cam2")
            self.assertEqual(metadata["views"]["back"]["camera"], "cam1")
            self.assertEqual(collector.save(payload)["count"], 1)

            payload["pair_id"] = str(uuid4())
            payload["views"]["back"]["camera"] = "cam2"
            with self.assertRaisesRegex(ValueError, "back view requires cam1"):
                collector.save(payload)
            self.assertEqual(collector.count(), 1)


if __name__ == "__main__":
    unittest.main()
