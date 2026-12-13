"""Scene perception for the kitting pipeline: where the three boxes are, and how many pieces of each colour lie in the grey box.

Source: the overhead ("head") camera, cam2 on the real cell. Classical colour segmentation (OpenCV), no learned model.
Run it with the arm OUT of the camera's view (the arm is grey like the crate and hides pieces): the pipeline moves to an
observe pose first.

  PixelToTable   image pixel -> base-frame (x, y), a homography fitted from >= 4 (pixel, tool-tip xy) pairs
                 (scripts/calibrate_overhead.py). Works on normalised pixels, so the camera resolution does not matter.
  detect_*       pure functions on a BGR image (testable on saved frames)
  CameraScene    cell camera -> Scene(source_xy, kit_xy, reject_xy, counts)
  BookkeepingScene  no vision: nominal station positions and our own tally (sim, tests, dry runs)

Known limits (honest): the homography is valid for ONE plane height; boxes have different rim heights, so a few cm of
parallax error remain on the kit / reject centres (the drop zone is 9-15 cm wide, so it is tolerable, the crate centre
is calibrated at its rim height). Piece counts are area / typical piece area: touching pieces of one colour are
estimated, pieces under the gripper are not seen. HSV thresholds were tuned on ONE real cam2 frame
(captures/real_ref/cam2_live.jpg): re-check them under the demo lighting with `python scripts/scene_perception.py --image f.jpg`.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

REPO = Path(__file__).resolve().parent.parent
HOMOGRAPHY_FILE = REPO / "config" / "overhead_homography.json"
COLORS = ("blue", "black", "beige")


# ----------------------------------------------------------------------------- pixel -> table
class PixelToTable:
    """Homography from normalised image coordinates (u / width, v / height) to base-frame x, y (m)."""

    def __init__(self, H: np.ndarray) -> None:
        self.H = np.asarray(H, dtype=float)
        if self.H.shape != (3, 3) or not np.isfinite(self.H).all() or np.linalg.matrix_rank(self.H) != 3:
            raise ValueError("invalid overhead homography")
        self.Hinv = np.linalg.inv(self.H)

    @classmethod
    def from_pairs(cls, norm_px, xy) -> "PixelToTable":
        """Direct linear transform from >= 4 pairs. Raises ValueError on degenerate input."""
        P, X = np.asarray(norm_px, float), np.asarray(xy, float)
        if len(P) < 4 or len(P) != len(X):
            raise ValueError("need at least 4 matching (pixel, xy) pairs")
        A = []
        for (u, v), (x, y) in zip(P, X):
            A.append([-u, -v, -1, 0, 0, 0, u * x, v * x, x])
            A.append([0, 0, 0, -u, -v, -1, u * y, v * y, y])
        _, s, Vt = np.linalg.svd(np.array(A))
        if s[7] < 1e-9:
            raise ValueError("the points are collinear or duplicated: spread them over the table")
        H = Vt[-1].reshape(3, 3)
        return cls(H / H[2, 2])

    def to_xy(self, u: float, v: float) -> tuple[float, float]:
        p = self.H @ np.array([u, v, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def to_norm_px(self, x: float, y: float) -> tuple[float, float]:
        p = self.Hinv @ np.array([x, y, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def residual_m(self, norm_px, xy) -> float:
        """Worst error (m) of the fit on its own pairs."""
        return max(math.dist(self.to_xy(*p), q) for p, q in zip(norm_px, xy))

    def save(self, path: Path = HOMOGRAPHY_FILE, pairs=None) -> None:
        data = {"H": self.H.tolist(), "note": "normalised pixel (u/w, v/h) -> base xy in m, one plane height"}
        if pairs is not None:
            data["pairs"] = pairs
        Path(path).write_text(json.dumps(data, indent=1))

    @classmethod
    def load(cls, path: Path = HOMOGRAPHY_FILE) -> "PixelToTable":
        return cls(np.array(json.loads(Path(path).read_text())["H"]))


# ----------------------------------------------------------------------------- vision config
@dataclass
class VisionConfig:
    """HSV ranges are OpenCV's (H 0-179, S, V 0-255). Tuned on one real cam2 frame."""

    green: tuple = (40, 85, 120, 255, 60, 255)  # kit bin: h0, h1, s0, s1, v0, v1
    blue_box: tuple = (100, 130, 100, 255, 40, 255)  # reject bin
    grey: tuple = (0, 179, 0, 60, 70, 190)  # source crate (the table is brighter, V > 190)
    blue: tuple = (95, 130, 110, 255, 50, 255)  # pieces
    beige: tuple = (12, 35, 45, 255, 110, 235)
    black_v_max: int = 95  # pieces: darker than the crate floor (V ~ 147)
    crate_outer_m: tuple = (0.384, 0.284)  # crate incl. rim (long, short side)
    floor_shrink: float = 0.14  # fraction of the crate rect ignored at the border (rim, walls)
    # typical top-down area of ONE piece lying flat, in m^2 (measured on the real frame; adjust with --image)
    piece_area_m2: dict = field(default_factory=lambda: {"blue": 0.0011, "black": 0.0012, "beige": 0.0008})
    min_blob_px_frac: float = 0.0006  # blobs smaller than this fraction of the image are noise


def _range(hsv, r):
    import cv2

    lo, hi = np.array([r[0], r[2], r[4]]), np.array([r[1], r[3], r[5]])
    return cv2.inRange(hsv, lo, hi)


def _clean(mask, k=3):
    import cv2

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k + 2, k + 2), np.uint8))


def _largest_hull_rect(mask, min_area):
    """(cv2 min-area rect ((cx, cy), (w, h), angle), blob area) around the largest blob's convex hull, or None."""
    import cv2

    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[i, cv2.CC_STAT_AREA] < min_area:
        return None
    pts = cv2.findNonZero((lab == i).astype(np.uint8))
    return cv2.minAreaRect(cv2.convexHull(pts)), int(st[i, cv2.CC_STAT_AREA])


def _roi_mask(shape, centre_px, radius_px):
    import cv2

    m = np.zeros(shape[:2], np.uint8)
    cv2.circle(m, (int(centre_px[0]), int(centre_px[1])), int(radius_px), 255, -1)
    return m


def detect_box(img_bgr, hsv_range, expected_px=None, radius_px=None, min_frac=0.002):
    """Centre (u, v in pixels) of the biggest region of this colour, optionally only near `expected_px`.
    Uses the hull's rectangle, so a box partly hidden by the arm still gets a good centre. Returns (u, v, area) or None."""
    import cv2

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask = _clean(_range(hsv, hsv_range))
    if expected_px is not None and radius_px is not None:
        mask = cv2.bitwise_and(mask, _roi_mask(mask.shape, expected_px, radius_px))
    found = _largest_hull_rect(mask, min_frac * mask.size)
    return None if found is None else (float(found[0][0][0]), float(found[0][0][1]), found[1])


@dataclass(frozen=True)
class PieceTarget:
    """One segmented piece (or touching clump) inside the source crate, in robot base-frame coordinates."""

    color: str
    xy: tuple[float, float]
    yaw: float  # tool-down heading aligning fingers to pinch across the narrow axis
    area_px: float
    estimated_count: int = 1


def _piece_masks_and_roi(img_bgr, crate_rect, cfg: VisionConfig):
    import cv2

    (cx, cy), (w, h), ang = crate_rect
    long_px, short_px = max(w, h), min(w, h)
    px_per_m = 0.5 * (long_px / cfg.crate_outer_m[0] + short_px / cfg.crate_outer_m[1])
    shrink = 1.0 - 2 * cfg.floor_shrink
    inner = ((cx, cy), (w * shrink, h * shrink), ang)
    roi = np.zeros(img_bgr.shape[:2], np.uint8)
    cv2.fillPoly(roi, [np.intp(cv2.boxPoints(inner))], 255)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    masks = {
        "blue": _range(hsv, cfg.blue),
        "beige": _range(hsv, cfg.beige),
        "black": cv2.inRange(hsv, np.array([0, 0, 0]), np.array([179, 110, cfg.black_v_max])),
    }
    return roi, masks, px_per_m


def count_pieces(img_bgr, crate_rect, cfg: VisionConfig) -> Counter:
    """Pieces per colour inside the crate rectangle (from cv2.minAreaRect, pixels). Self-scaling: the crate's known
    outer size gives pixels per metre, so no camera intrinsics are needed."""
    import cv2

    roi, masks, px_per_m = _piece_masks_and_roi(img_bgr, crate_rect, cfg)
    counts: Counter = Counter()
    min_px = cfg.min_blob_px_frac * roi.size
    for color, m in masks.items():
        m = _clean(cv2.bitwise_and(m, roi), 3)
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        one_piece_px = cfg.piece_area_m2[color] * px_per_m**2
        for i in range(1, n):
            area = st[i, cv2.CC_STAT_AREA]
            if area >= max(min_px, 0.35 * one_piece_px):  # a visible fragment of a piece still counts as one
                counts[color] += max(1, int(round(area / one_piece_px)))
    return counts


def locate_pieces(img_bgr, crate_rect, p2t: PixelToTable, cfg: VisionConfig) -> tuple[PieceTarget, ...]:
    """Return base-frame (x, y) and narrow-axis pinch yaw for every segmented piece inside the crate."""
    import cv2

    h_img, w_img = img_bgr.shape[:2]
    roi, masks, px_per_m = _piece_masks_and_roi(img_bgr, crate_rect, cfg)
    min_px = cfg.min_blob_px_frac * roi.size
    targets: list[PieceTarget] = []
    for color, m in masks.items():
        m = _clean(cv2.bitwise_and(m, roi), 3)
        n, labels, st, centroids = cv2.connectedComponentsWithStats(m)
        one_piece_px = cfg.piece_area_m2[color] * px_per_m**2
        for i in range(1, n):
            area = float(st[i, cv2.CC_STAT_AREA])
            if area < max(min_px, 0.35 * one_piece_px):
                continue
            cu, cv_y = float(centroids[i][0]), float(centroids[i][1])
            xy = p2t.to_xy(cu / w_img, cv_y / h_img)
            pts = cv2.findNonZero((labels == i).astype(np.uint8))
            yaw = 0.0
            if pts is not None and len(pts) >= 3:
                corners = cv2.boxPoints(cv2.minAreaRect(pts))
                base_corners = np.array([p2t.to_xy(float(u) / w_img, float(v) / h_img) for u, v in corners])
                e1 = base_corners[1] - base_corners[0]
                e2 = base_corners[2] - base_corners[1]
                long_axis = e1 if float(np.linalg.norm(e1)) >= float(np.linalg.norm(e2)) else e2
                if float(np.linalg.norm(long_axis)) > 1e-6:
                    yaw = math.atan2(float(long_axis[1]), float(long_axis[0]))
            est = max(1, int(round(area / one_piece_px)))
            targets.append(PieceTarget(color=color, xy=xy, yaw=yaw, area_px=area, estimated_count=est))
    return tuple(targets)


# ----------------------------------------------------------------------------- scenes
@dataclass
class Scene:
    source_xy: tuple[float, float]
    kit_xy: tuple[float, float]
    reject_xy: tuple[float, float]
    counts: Counter  # pieces seen in the source box, by colour
    notes: list = field(default_factory=list)  # what could not be detected (the caller decides what to do)
    reliable: bool = True  # All three boxes must be detected before picking.
    pieces: tuple[PieceTarget, ...] = ()  # optional base-frame piece poses for vision-IK fallback / scrambling


class SceneSource(Protocol):
    def observe(self) -> Scene: ...


class BookkeepingScene:
    """No camera: the nominal station positions and the run's own tally (`counts` is read live)."""

    def __init__(self, stations, counts) -> None:
        self.st, self.counts = stations, counts

    def observe(self) -> Scene:
        return Scene(tuple(self.st.source_xy), tuple(self.st.kit_xy), tuple(self.st.reject_xy), Counter(self.counts), ["bookkeeping, no vision"])


class CameraScene:
    def __init__(self, cell, stations, p2t: PixelToTable, cfg: VisionConfig | None = None, camera: str = "cam2",
                 search_radius_m: float = 0.10) -> None:
        self.cell, self.st, self.p2t, self.cfg, self.camera, self.radius_m = cell, stations, p2t, cfg or VisionConfig(), camera, search_radius_m

    def grab(self) -> np.ndarray:
        import cv2

        arr = np.asarray(self.cell.image_array(self.camera))
        return arr if arr.ndim == 3 else cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)  # cell_api gives BGR

    def observe(self) -> Scene:
        return self.observe_image(self.grab())

    def observe_image(self, img) -> Scene:
        import cv2

        h, w = img.shape[:2]
        cfg, notes = self.cfg, []
        px = lambda xy: np.array(self.p2t.to_norm_px(*xy)) * (w, h)  # noqa: E731
        # ~ metres -> pixels near the middle of the table: scale from the crate's expected size is not known yet, use H
        c0 = px(self.st.source_xy)
        one_m_px = float(np.linalg.norm(px((self.st.source_xy[0] + 0.1, self.st.source_xy[1])) - c0)) * 10.0
        r = self.radius_m * one_m_px

        out, rects = {}, {}
        for name, rng, xy in (("kit", cfg.green, self.st.kit_xy), ("reject", cfg.blue_box, self.st.reject_xy)):
            f = detect_box(img, rng, px(xy), r, 0.001)
            if f is None:
                notes.append(f"{name} box not found")
                out[name] = tuple(xy)
            else:
                out[name] = self.p2t.to_xy(f[0] / w, f[1] / h)

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = _clean(_range(hsv, cfg.grey), 5)
        mask = cv2.bitwise_and(mask, _roi_mask(mask.shape, c0, 1.6 * self.radius_m * one_m_px + 0.12 * one_m_px))
        found = _largest_hull_rect(mask, 0.02 * mask.size)
        counts: Counter = Counter()
        reliable = found is not None
        if found is not None:
            rect = found[0]
            long_px, short_px = max(rect[1]), min(rect[1])
            expect_long = cfg.crate_outer_m[0] * one_m_px
            ratio_ok = 1.15 <= long_px / max(short_px, 1.0) <= 1.65
            size_ok = 0.7 * expect_long <= long_px <= 1.3 * expect_long
            if not (ratio_ok and size_ok):  # e.g. the arm (also grey) is in view and merged with the crate
                reliable = False
                notes.append(f"grey blob {long_px:.0f}x{short_px:.0f}px does not look like the crate (expected long side ~{expect_long:.0f}px): arm in view?")
        else:
            notes.append("source crate not found")
        pieces: tuple[PieceTarget, ...] = ()
        if reliable:
            out["source"] = self.p2t.to_xy(rect[0][0] / w, rect[0][1] / h)
            counts = count_pieces(img, rect, cfg)
            pieces = locate_pieces(img, rect, self.p2t, cfg)
        else:
            out["source"] = tuple(self.st.source_xy)
        return Scene(out["source"], out["kit"], out["reject"], counts, notes, reliable and not notes, pieces=pieces)


# ----------------------------------------------------------------------------- CLI: look at a saved frame
def main() -> int:
    ap = argparse.ArgumentParser(description="Count pieces / find the crate on a saved overhead frame (needs opencv)")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", help="write an overlay image here")
    args = ap.parse_args()
    import cv2

    img = cv2.imread(args.image)
    cfg = VisionConfig()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = _clean(_range(hsv, cfg.grey), 5)
    found = _largest_hull_rect(mask, 0.02 * mask.size)
    if found is None:
        print("no crate found")
        return 1
    rect = found[0]
    print("crate centre px:", [round(v) for v in rect[0]], "size px:", [round(v) for v in rect[1]])
    print("pieces:", dict(count_pieces(img, rect, cfg)))
    green = detect_box(img, cfg.green)
    print("kit (green) centre px:", None if green is None else [round(v) for v in green[:2]])
    if args.out:
        ov = img.copy()
        cv2.polylines(ov, [np.intp(cv2.boxPoints(rect))], True, (0, 0, 255), 3)
        cv2.imwrite(args.out, ov)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
