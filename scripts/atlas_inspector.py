"""Two-view OpenCV inspection. One calibrated atlas per colour under ROOT/<color>/config.json."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from defect_baselines import atlas_pair, read_image, rect_slice

CAMERAS = {"front": "cam2", "back": "cam1"}


class AtlasInspector:
    def __init__(self, cell, root, output, colors=("blue", "black", "beige")):
        self.cell, self.output, self.records = cell, Path(output), []
        self.atlases = {}
        for color in colors:
            folder = Path(root) / color
            config = json.loads((folder / "config.json").read_text())
            spec = config["atlas"]
            references = {v: folder / spec[v]["reference"] for v in CAMERAS}
            check = atlas_pair(references, spec, folder)
            if check["decision"] != "intact":
                raise ValueError(f"Invalid {color} atlas: {check}")
            self.atlases[color] = (spec, folder, {v: read_image(p) for v, p in references.items()})

    def classify(self, paths):
        """Match both aligned housing patches in colour. Never assume the requested colour."""
        frames = {v: read_image(path) for v, path in paths.items()}
        candidates = []
        for color, (spec, folder, refs) in self.atlases.items():
            pair = atlas_pair(paths, spec, folder)
            if any("error" in view for view in pair["views"].values()):
                continue
            errors = []
            for v, result in pair["views"].items():
                if result["decision"] == "inconclusive":
                    break
                dx, dy = result["alignment"]["offset_px"]
                x, y, w, h = spec[v]["anchor"]
                height, width = refs[v].shape[:2]
                a = refs[v][rect_slice([x, y, w, h], width, height)]
                b = frames[v][rect_slice([x+dx, y+dy, w, h], width, height)]
                errors.append(float(cv2.absdiff(a, b).mean()))
            if len(errors) == 2:
                candidates.append((max(errors), color, pair))
        candidates.sort()
        # Mean absolute 8-bit BGR error, not a probability. Ambiguity requires a fresh pair.
        if not candidates or candidates[0][0] > 25 or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 8):
            return {"decision": "inconclusive", "color": "unknown", "views": {}}
        error, color, pair = candidates[0]
        return dict(pair, color=color, anchor_error=error)

    def inspect(self, expected_color, needed):
        from kitting_pipeline import Verdict
        folder = self.output / f"pair-{len(self.records)+1:03d}"
        folder.mkdir(parents=True, exist_ok=False)
        paths = {v: folder / f"{v}.jpg" for v in CAMERAS}
        for v, camera in CAMERAS.items():
            paths[v].write_bytes(bytes(self.cell.image(camera)))
        try:
            result = self.classify(paths)
        except (ValueError, cv2.error) as exc:
            result = {"decision": "inconclusive", "color": "unknown", "views": {}, "error": str(exc)}
        result["requested"] = expected_color
        (folder / "result.json").write_text(json.dumps(result, indent=2))
        self.records.append((folder, result))
        color, decision = result["color"], result["decision"]
        if decision == "inconclusive":
            return Verdict("unknown", False, 0., "reject", f"Atlas inconclusive: {folder}", unavailable=True)
        broken = decision == "broken"
        action = "reject" if broken else "kit" if color in needed else "return_to_source"
        # The pipeline confidence gate here represents conclusive / inconclusive only.
        return Verdict(color, broken, 1., action, f"Atlas {decision}: {folder}")
