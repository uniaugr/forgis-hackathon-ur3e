"""Regression checks for inspection, alignment failures, and vote behavior."""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from defect_baselines import atlas_pair, vote


def test_atlas_and_vote():
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        reference = np.full((200, 240, 3), 235, dtype=np.uint8)
        cv2.rectangle(reference, (40, 35), (200, 135), (45, 45, 45), -1)
        cv2.circle(reference, (75, 60), 8, (240, 240, 240), -1)
        cv2.rectangle(reference, (60, 135), (85, 180), (45, 45, 45), -1)
        cv2.rectangle(reference, (155, 135), (180, 180), (45, 45, 45), -1)
        cv2.imwrite(str(directory / "reference.png"), reference)
        good = cv2.warpAffine(reference, np.float32([[1, 0, 3], [0, 1, 2]]), (240, 200), borderValue=(235, 235, 235))
        broken = good.copy()
        cv2.rectangle(broken, (62, 140), (90, 187), (235, 235, 235), -1)
        cv2.imwrite(str(directory / "good.png"), good)
        cv2.imwrite(str(directory / "broken.png"), broken)
        view = {
            "reference": "reference.png",
            "anchor": [50, 40, 80, 70],
            "min_alignment": 0.8,
            "max_shift_px": 10,
            "regions": [{"name": "foot", "rect": [50, 130, 45, 65], "method": "missing_edges", "threshold": 0.2}],
        }
        config = {"front": view, "back": view}
        for images, expected in [
            ({"front": "good.png", "back": "good.png"}, "intact"),
            ({"front": "broken.png", "back": "good.png"}, "broken"),
            ({"front": "missing.png", "back": "good.png"}, "inconclusive"),
            ({"front": "good.png"}, "inconclusive"),
        ]:
            paths = {name: directory / filename for name, filename in images.items()}
            assert atlas_pair(paths, config, directory)["decision"] == expected
        for a, b, expected in [
            ("intact", "intact", "intact"),
            ("intact", "broken", "broken"),
            ("broken", "inconclusive", "broken"),
            ("intact", "inconclusive", "inconclusive"),
        ]:
            assert vote({"decision": a}, {"decision": b})["decision"] == expected


if __name__ == "__main__":
    test_atlas_and_vote()
    print("ok test_atlas_and_vote")
