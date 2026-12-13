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
    """Pixel <-> base-frame (x, y) mapping on normalised image coordinates (u / width, v / height).

    Supports either a pure 3x3 homography `H` (from `scripts/calibrate_overhead.py` or `sim_layout.json`)
    or a full calibrated camera (`camera_matrix`, `distortion`, `base_from_camera`, `image_size`), which
    undistorts pixels and intersects rays at any requested plane height `z` (eliminating bin/piece parallax)
    while remaining drop-in compatible with `H`-only callers.
    """

    def __init__(
        self,
        H: np.ndarray,
        *,
        K: np.ndarray | None = None,
        dist: np.ndarray | None = None,
        base_from_camera: np.ndarray | None = None,
        image_size: tuple[int, int] | None = None,
        default_z: float = 0.030,
    ) -> None:
        self.H = np.asarray(H, dtype=float)
        if self.H.shape != (3, 3) or not np.isfinite(self.H).all() or np.linalg.matrix_rank(self.H) != 3:
            raise ValueError("invalid overhead homography")
        self.Hinv = np.linalg.inv(self.H)
        self.K = None if K is None else np.asarray(K, dtype=float)
        self.dist = None if dist is None else np.asarray(dist, dtype=float).reshape(-1)
        self.base_from_camera = None if base_from_camera is None else np.asarray(base_from_camera, dtype=float)
        self.camera_from_base = None if self.base_from_camera is None else np.linalg.inv(self.base_from_camera)
        self.image_size = None if image_size is None else (int(image_size[0]), int(image_size[1]))
        self.default_z = float(default_z)

    def _norm_to_cal_px(self, u: float, v: float, img_shape=None) -> tuple[float, float]:
        assert self.image_size is not None
        cal_w, cal_h = self.image_size
        if img_shape is not None:
            h, w = int(img_shape[0]), int(img_shape[1])
            if abs((w / max(h, 1)) - (cal_w / max(cal_h, 1))) > 0.05 and abs(w / max(h, 1) - 1.0) < 0.05:
                # Full-sensor 1:1 cam2 frame (2840x2840): 2240x1680 is a centred crop.
                full = 2840.0
                return u * full - 0.5 * (full - cal_w), v * full - 0.5 * (full - cal_h)
        return u * cal_w, v * cal_h

    def _cal_px_to_norm(self, u_cal: float, v_cal: float, img_shape=None) -> tuple[float, float]:
        assert self.image_size is not None
        cal_w, cal_h = self.image_size
        if img_shape is not None:
            h, w = int(img_shape[0]), int(img_shape[1])
            if abs((w / max(h, 1)) - (cal_w / max(cal_h, 1))) > 0.05 and abs(w / max(h, 1) - 1.0) < 0.05:
                full = 2840.0
                return (u_cal + 0.5 * (full - cal_w)) / full, (v_cal + 0.5 * (full - cal_h)) / full
        return u_cal / cal_w, v_cal / cal_h

    def homography_at_z(self, z: float, img_shape=None) -> np.ndarray:
        """Exact pinhole 3x3 homography (normalised pixel -> base xy) at horizontal plane `z` (m)."""
        if self.K is None or self.camera_from_base is None or self.image_size is None:
            return self.H.copy()
        cal_w, cal_h = self.image_size
        R_cb, t_cb = self.camera_from_base[:3, :3], self.camera_from_base[:3, 3]
        M_px = self.K @ np.column_stack([R_cb[:, 0], R_cb[:, 1], R_cb[:, 2] * float(z) + t_cb])
        if img_shape is not None:
            h, w = int(img_shape[0]), int(img_shape[1])
            if abs((w / max(h, 1)) - (cal_w / max(cal_h, 1))) > 0.05 and abs(w / max(h, 1) - 1.0) < 0.05:
                full = 2840.0
                ox, oy = 0.5 * (full - cal_w), 0.5 * (full - cal_h)
                S = np.array([[1.0 / full, 0.0, ox / full], [0.0, 1.0 / full, oy / full], [0.0, 0.0, 1.0]])
            else:
                S = np.array([[1.0 / cal_w, 0.0, 0.0], [0.0, 1.0 / cal_h, 0.0], [0.0, 0.0, 1.0]])
        else:
            S = np.array([[1.0 / cal_w, 0.0, 0.0], [0.0, 1.0 / cal_h, 0.0], [0.0, 0.0, 1.0]])
        H = np.linalg.inv(S @ M_px)
        return H / H[2, 2]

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

    @classmethod
    def from_camera_calibration(
        cls,
        calib: dict | Path,
        z_plane: float = 0.030,
    ) -> "PixelToTable":
        """Build a full distortion-aware, multi-plane PixelToTable from a ChArUco hand-eye calibration JSON."""
        data = json.loads(Path(calib).read_text()) if isinstance(calib, (str, Path)) else calib
        K = np.asarray(data["camera_matrix"], dtype=float)
        dist = np.asarray(data.get("distortion", [0, 0, 0, 0, 0]), dtype=float).reshape(-1)
        T_bc = np.asarray(data["base_from_camera"], dtype=float)
        w_cal, h_cal = int(data["image_size"][0]), int(data["image_size"][1])
        T_cb = np.linalg.inv(T_bc)
        R_cb, t_cb = T_cb[:3, :3], T_cb[:3, 3]
        M_px = K @ np.column_stack([R_cb[:, 0], R_cb[:, 1], R_cb[:, 2] * float(z_plane) + t_cb])
        S = np.array([[1.0 / w_cal, 0.0, 0.0], [0.0, 1.0 / h_cal, 0.0], [0.0, 0.0, 1.0]])
        H = np.linalg.inv(S @ M_px)
        H = H / H[2, 2]
        return cls(H, K=K, dist=dist, base_from_camera=T_bc, image_size=(w_cal, h_cal), default_z=float(z_plane))

    def to_xy(self, u: float, v: float, z: float | None = None, img_shape=None) -> tuple[float, float]:
        if self.K is not None and self.base_from_camera is not None and self.image_size is not None:
            u_cal, v_cal = self._norm_to_cal_px(u, v, img_shape)
            z_use = self.default_z if z is None else float(z)
            if self.dist is not None and np.any(self.dist != 0):
                try:
                    import cv2

                    und = cv2.undistortPoints(np.array([[[u_cal, v_cal]]], dtype=np.float64), self.K, self.dist)[0, 0]
                    ray_cam = np.array([float(und[0]), float(und[1]), 1.0])
                except ImportError:
                    ray_cam = np.linalg.solve(self.K, np.array([u_cal, v_cal, 1.0]))
            else:
                ray_cam = np.linalg.solve(self.K, np.array([u_cal, v_cal, 1.0]))
            ray_base = self.base_from_camera[:3, :3] @ ray_cam
            orig_base = self.base_from_camera[:3, 3]
            s = (z_use - orig_base[2]) / ray_base[2]
            p = orig_base + s * ray_base
            return float(p[0]), float(p[1])
        p = self.H @ np.array([u, v, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def to_norm_px(self, x: float, y: float, z: float | None = None, img_shape=None) -> tuple[float, float]:
        if self.K is not None and self.camera_from_base is not None and self.image_size is not None:
            z_use = self.default_z if z is None else float(z)
            if self.dist is not None and np.any(self.dist != 0):
                try:
                    import cv2

                    rvec, _ = cv2.Rodrigues(self.camera_from_base[:3, :3])
                    tvec = self.camera_from_base[:3, 3]
                    uv, _ = cv2.projectPoints(np.array([[float(x), float(y), z_use]]), rvec, tvec, self.K, self.dist)
                    return self._cal_px_to_norm(float(uv[0, 0, 0]), float(uv[0, 0, 1]), img_shape)
                except ImportError:
                    pass
            p_cam = self.camera_from_base[:3, :3] @ np.array([float(x), float(y), z_use]) + self.camera_from_base[:3, 3]
            q = self.K @ p_cam
            return self._cal_px_to_norm(float(q[0] / q[2]), float(q[1] / q[2]), img_shape)
        p = self.Hinv @ np.array([x, y, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def residual_m(self, norm_px, xy) -> float:
        """Worst error (m) of the fit on its own pairs."""
        return max(math.dist(self.to_xy(*p), q) for p, q in zip(norm_px, xy))

    def save(self, path: Path = HOMOGRAPHY_FILE, pairs=None, extra: dict | None = None) -> None:
        data: dict = {"H": self.H.tolist(), "note": "normalised pixel (u/w, v/h) -> base xy in m"}
        if self.K is not None and self.base_from_camera is not None and self.image_size is not None:
            data.update(
                {
                    "z_plane_m": self.default_z,
                    "image_size": list(self.image_size),
                    "camera_matrix": self.K.tolist(),
                    "distortion": [] if self.dist is None else self.dist.tolist(),
                    "base_from_camera": self.base_from_camera.tolist(),
                    "H_by_plane": {
                        "table_z0.000": self.homography_at_z(0.000).tolist(),
                        "piece_z0.030": self.homography_at_z(0.030).tolist(),
                        "bins_z0.095": self.homography_at_z(0.095).tolist(),
                        "crate_rim_z0.127": self.homography_at_z(0.127).tolist(),
                    },
                }
            )
        if pairs is not None:
            data["pairs"] = pairs
        if extra:
            data.update(extra)
        Path(path).write_text(json.dumps(data, indent=2) + "\n")

    @classmethod
    def load(cls, path: Path = HOMOGRAPHY_FILE) -> "PixelToTable":
        data = json.loads(Path(path).read_text())
        if "camera_matrix" in data and "base_from_camera" in data and "image_size" in data:
            return cls(
                np.array(data["H"]),
                K=np.array(data["camera_matrix"]),
                dist=np.array(data.get("distortion", [0, 0, 0, 0, 0])),
                base_from_camera=np.array(data["base_from_camera"]),
                image_size=(int(data["image_size"][0]), int(data["image_size"][1])),
                default_z=float(data.get("z_plane_m", 0.030)),
            )
        return cls(np.array(data["H"]))

    @classmethod
    def from_cam_overhead(
        cls,
        layout_path: Path = REPO / "config" / "sim_layout.json",
        z_plane: float = 0.07,
        dataset_crop: bool = False,
    ) -> "PixelToTable":
        """Bootstrap homography from calibrated cam_overhead extrinsics/intrinsics in sim_layout.json.

        Valid for one horizontal plane `z_plane` (m). Use `scripts/calibrate_overhead.py` for ~2 mm accuracy.
        """
        cam = json.loads(Path(layout_path).read_text())["cam_overhead"]
        pos = np.array(cam["pos"], dtype=float)
        tgt = np.array(cam["target"], dtype=float)
        fwd = tgt - pos
        fwd /= float(np.linalg.norm(fwd))
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
        right /= float(np.linalg.norm(right))
        down = np.cross(fwd, right)
        down /= float(np.linalg.norm(down))
        if down[0] < 0:
            down, right = -down, -right
        ap_w = float(cam["horizontal_aperture"])
        if dataset_crop:
            fx = float(cam["focal_length"]) / ap_w
            fy = fx * (float(cam["width"]) / float(cam["height"]))
        else:
            fx = float(cam.get("full_sensor_focal_length", cam["focal_length"])) / ap_w
            fy = fx
        K = np.array([[fx, 0.0, 0.5], [0.0, fy, 0.5], [0.0, 0.0, 1.0]])
        R = np.vstack([right, down, fwd])
        t = -R @ pos
        M = K @ np.column_stack([R[:, 0], R[:, 1], R[:, 2] * float(z_plane) + t])
        H = np.linalg.inv(M)
        return cls(H / H[2, 2])


# ----------------------------------------------------------------------------- vision config
@dataclass
class VisionConfig:
    """HSV ranges are OpenCV's (H 0-179, S, V 0-255). Tuned on one real cam2 frame."""

    green: tuple = (40, 85, 120, 255, 60, 255)  # kit bin: h0, h1, s0, s1, v0, v1
    blue_box: tuple = (100, 130, 100, 255, 40, 255)  # reject bin
    grey: tuple = (0, 179, 0, 60, 70, 190)  # source crate (the table is brighter, V > 190)
    blue: tuple = (95, 130, 110, 255, 50, 255)  # pieces
    beige: tuple = (12, 35, 24, 255, 150, 255)
    black_v_max: int = 120  # pieces: darker than the crate floor (V ~ 147)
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


def locate_pieces(
    img_bgr,
    crate_rect,
    p2t: PixelToTable,
    cfg: VisionConfig,
    piece_z: float | None = None,
) -> tuple[PieceTarget, ...]:
    """Return base-frame (x, y) and narrow-axis pinch yaw for every segmented piece inside the crate."""
    import cv2

    h_img, w_img = img_bgr.shape[:2]
    shape = (h_img, w_img)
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
            xy = p2t.to_xy(cu / w_img, cv_y / h_img, z=piece_z, img_shape=shape)
            pts = cv2.findNonZero((labels == i).astype(np.uint8))
            yaw = 0.0
            if pts is not None and len(pts) >= 3:
                corners = cv2.boxPoints(cv2.minAreaRect(pts))
                base_corners = np.array(
                    [p2t.to_xy(float(u) / w_img, float(v) / h_img, z=piece_z, img_shape=shape) for u, v in corners]
                )
                e1 = base_corners[1] - base_corners[0]
                e2 = base_corners[2] - base_corners[1]
                long_axis = e1 if float(np.linalg.norm(e1)) >= float(np.linalg.norm(e2)) else e2
                if float(np.linalg.norm(long_axis)) > 1e-6:
                    yaw = math.atan2(float(long_axis[1]), float(long_axis[0]))
            est = max(1, int(round(area / one_piece_px)))
            targets.append(PieceTarget(color=color, xy=xy, yaw=yaw, area_px=area, estimated_count=est))
    return tuple(targets)


def _workspace_mask(shape, p2t: PixelToTable, workspace_xy, z: float = 0.0) -> np.ndarray:
    import cv2

    h, w = shape[:2]
    if workspace_xy is None:
        return np.full((h, w), 255, np.uint8)
    (x0, y0), (x1, y1) = workspace_xy
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    pts = np.array(
        [[p2t.to_norm_px(x, y, z=z, img_shape=(h, w))[0] * w, p2t.to_norm_px(x, y, z=z, img_shape=(h, w))[1] * h] for x, y in corners],
        dtype=np.int32,
    )
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, pts, 255)
    return mask


def _find_crate_adaptive(hsv, roi_mask, cfg: VisionConfig, one_m_px: float):
    """Find the grey source crate, stepping the upper V bound down if dim table shadows merged into the rim."""
    import cv2

    expect_long = cfg.crate_outer_m[0] * one_m_px
    expect_short = cfg.crate_outer_m[1] * one_m_px
    h0, h1, s0, s1, v0, v1_cfg = cfg.grey
    v1_tries = [v1_cfg] + [v for v in (175, 165, 155) if v < v1_cfg]
    first_found = None
    for v1 in v1_tries:
        gm = cv2.bitwise_and(_clean(_range(hsv, (h0, h1, s0, s1, v0, v1)), 5), roi_mask)
        found = _largest_hull_rect(gm, 0.02 * gm.size)
        if found is None:
            continue
        if first_found is None:
            first_found = found
        rect = found[0]
        long_px, short_px = max(rect[1]), min(rect[1])
        ratio_ok = 1.15 <= long_px / max(short_px, 1.0) <= 1.65
        size_ok = (0.72 * expect_long <= long_px <= 1.28 * expect_long) and (
            0.72 * expect_short <= short_px <= 1.28 * expect_short
        )
        if ratio_ok and size_ok:
            return rect, True, None
        # Only step V down when the blob was TOO BIG (merged with table shadow); don't retry if too small.
        if long_px < expect_long and short_px < expect_short:
            break
    if first_found is None:
        return None, False, "source crate not found"
    rect = first_found[0]
    long_px, short_px = max(rect[1]), min(rect[1])
    return (
        rect,
        False,
        f"grey blob {long_px:.0f}x{short_px:.0f}px does not look like the crate "
        f"(expected ~{expect_long:.0f}x{expect_short:.0f}px): arm in view?",
    )


def detect_bins_global(
    img_bgr: np.ndarray,
    p2t: PixelToTable,
    cfg: VisionConfig | None = None,
    workspace_xy: tuple[tuple[float, float], tuple[float, float]] | None = None,
    nominal_stations=None,
) -> Scene:
    """Discover all three bin centres globally inside the workspace (no hardcoded bin-position prior needed).

    1. Masks to `workspace_xy` (projected via `p2t`) so off-table clutter (chairs, floor) is ignored.
    2. Finds the grey source crate validated by physical size and aspect ratio.
    3. Masks out the grey crate, then finds the green kit bin and blue reject bin outside it.
    """
    import cv2

    cfg = cfg or VisionConfig()
    h, w = img_bgr.shape[:2]
    shape = (h, w)
    notes: list[str] = []
    source_floor_z = float(getattr(nominal_stations, "source_floor_z", 0.012))
    source_top_z = float(getattr(nominal_stations, "source_top_z", 0.127))
    kit_top_z = float(getattr(nominal_stations, "kit_top_z", 0.095))
    reject_top_z = float(getattr(nominal_stations, "reject_top_z", 0.095))
    source_mid_z = 0.5 * (source_floor_z + source_top_z)
    piece_z = 0.008

    ws_xy_bins = (
        ((workspace_xy[0][0] - 0.04, workspace_xy[0][1]), (workspace_xy[1][0] + 0.08, workspace_xy[1][1]))
        if workspace_xy is not None
        else None
    )
    ws_mask = _workspace_mask(img_bgr.shape, p2t, ws_xy_bins, z=0.0)
    # Approximate px/m near the workspace centre (or nominal source_xy)
    ref_xy = (
        tuple(nominal_stations.source_xy)
        if nominal_stations is not None
        else (
            (0.5 * (workspace_xy[0][0] + workspace_xy[1][0]), 0.5 * (workspace_xy[0][1] + workspace_xy[1][1]))
            if workspace_xy is not None
            else (0.30, -0.25)
        )
    )
    px = lambda xy, z=source_mid_z: np.array(p2t.to_norm_px(*xy, z=z, img_shape=shape)) * (w, h)  # noqa: E731
    c0 = px(ref_xy)
    one_m_px = float(np.linalg.norm(px((ref_xy[0] + 0.1, ref_xy[1])) - c0)) * 10.0

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    crate_roi = ws_mask.copy()
    # Exclude the grey UR3 base pedestal around (0, 0) so it never merges into the grey crate hull.
    base_px = px((0.0, 0.0), 0.0)
    cv2.circle(crate_roi, (int(round(base_px[0])), int(round(base_px[1]))), int(round(0.16 * one_m_px)), 0, -1)
    crate_rect, crate_ok, crate_note = _find_crate_adaptive(hsv, crate_roi, cfg, one_m_px)
    if crate_note is not None:
        notes.append(crate_note)

    outside_crate = ws_mask.copy()
    if crate_ok and crate_rect is not None:
        # Exclude only the crate interior (88% of outer rim) so blue blocks inside the crate aren't mistaken
        # for the blue reject bin, without masking adjacent bins touching the outer grey crate wall.
        inner = (crate_rect[0], (crate_rect[1][0] * 0.88, crate_rect[1][1] * 0.88), crate_rect[2])
        cv2.fillPoly(outside_crate, [np.intp(cv2.boxPoints(inner))], 0)

    out: dict[str, tuple[float, float]] = {}
    if crate_ok and crate_rect is not None:
        out["source"] = p2t.to_xy(crate_rect[0][0] / w, crate_rect[0][1] / h, z=source_floor_z, img_shape=shape)
        counts = count_pieces(img_bgr, crate_rect, cfg)
        pieces = locate_pieces(img_bgr, crate_rect, p2t, cfg, piece_z=piece_z)
    else:
        out["source"] = tuple(nominal_stations.source_xy) if nominal_stations is not None else ref_xy
        counts = Counter()
        pieces = ()

    for name, rng, fallback_xy, bin_z in (
        ("kit", cfg.green, tuple(nominal_stations.kit_xy) if nominal_stations is not None else (0.155, -0.34), kit_top_z),
        ("reject", cfg.blue_box, tuple(nominal_stations.reject_xy) if nominal_stations is not None else (0.162, -0.145), reject_top_z),
    ):
        bmask = cv2.bitwise_and(_clean(_range(hsv, rng), 5), outside_crate)
        f = _largest_hull_rect(bmask, 0.001 * bmask.size)
        if f is None:
            notes.append(f"{name} box not found")
            out[name] = fallback_xy
        else:
            out[name] = p2t.to_xy(float(f[0][0][0]) / w, float(f[0][0][1]) / h, z=bin_z, img_shape=shape)

    return Scene(out["source"], out["kit"], out["reject"], counts, notes, crate_ok and not notes, pieces=pieces)


def count_pieces_wrist(img_bgr: np.ndarray, cfg: VisionConfig | None = None) -> tuple[Counter, bool, list[str]]:
    """Count pieces per colour in the grey crate from the wrist camera (`cam1`) while hovering over the crate centre."""
    import cv2

    cfg = cfg or VisionConfig()
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # Crate floor is neutral medium grey (S <= 22, 120 <= V <= 205), darker than the white table.
    floor = _clean(cv2.inRange(hsv, np.array([0, 0, 120]), np.array([179, 22, 205])), 9)
    n, lab, st, _ = cv2.connectedComponentsWithStats(floor)
    if n < 2:
        return Counter(), False, ["crate floor not visible in wrist camera"]
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[i, cv2.CC_STAT_AREA] < 0.05 * h * w:
        return Counter(), False, ["crate floor area too small in wrist camera"]
    pts = cv2.findNonZero((lab == i).astype(np.uint8) * 255)
    hull = cv2.convexHull(pts)
    hull_area = float(cv2.contourArea(hull))
    if hull_area < 0.10 * h * w:
        return Counter(), False, ["crate hull too small in wrist camera"]

    roi = np.zeros((h, w), np.uint8)
    cv2.fillPoly(roi, [hull], 255)
    k = max(5, int(0.06 * min(h, w)))
    roi = cv2.erode(roi, np.ones((k, k), np.uint8))

    # Exclude dark gripper fingers touching the top border of cam1.
    dark = (hsv[:, :, 2] < 75).astype(np.uint8) * 255
    dn, dlab, dst, _ = cv2.connectedComponentsWithStats(dark)
    for j in range(1, dn):
        if dst[j, cv2.CC_STAT_TOP] <= 20:
            finger = cv2.dilate((dlab == j).astype(np.uint8) * 255, np.ones((19, 19), np.uint8))
            roi = cv2.bitwise_and(roi, cv2.bitwise_not(finger))

    px_per_m = math.sqrt(hull_area / 0.085)
    masks = {
        "blue": _range(hsv, cfg.blue),
        "beige": cv2.inRange(hsv, np.array([8, 22, 125]), np.array([32, 110, 235])),
        "black": cv2.inRange(hsv, np.array([0, 0, 0]), np.array([179, 85, 72])),
    }
    counts: Counter = Counter()
    min_px = 0.001 * roi.size
    for color, m in masks.items():
        m = _clean(cv2.bitwise_and(m, roi), 5)
        cn, _, cst, _ = cv2.connectedComponentsWithStats(m)
        one_px = cfg.piece_area_m2[color] * px_per_m**2
        for c_idx in range(1, cn):
            area = cst[c_idx, cv2.CC_STAT_AREA]
            if area >= max(min_px, 0.35 * one_px):
                counts[color] += max(1, int(round(area / one_px)))
    return counts, True, []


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

    def detect_bins(self, workspace_xy=None) -> Scene:
        """Global startup discovery of all three bins inside `workspace_xy`."""
        return detect_bins_global(self.grab(), self.p2t, self.cfg, workspace_xy=workspace_xy, nominal_stations=self.st)

    def observe_image(self, img) -> Scene:
        import cv2

        h, w = img.shape[:2]
        shape = (h, w)
        cfg, notes = self.cfg, []
        source_floor_z = float(getattr(self.st, "source_floor_z", 0.012))
        source_top_z = float(getattr(self.st, "source_top_z", 0.127))
        kit_top_z = float(getattr(self.st, "kit_top_z", 0.095))
        reject_top_z = float(getattr(self.st, "reject_top_z", 0.095))
        source_mid_z = 0.5 * (source_floor_z + source_top_z)
        piece_z = 0.008

        px = lambda xy, z=source_mid_z: np.array(self.p2t.to_norm_px(*xy, z=z, img_shape=shape)) * (w, h)  # noqa: E731
        # ~ metres -> pixels near the middle of the table: scale from the crate's expected size is not known yet, use H
        c0 = px(self.st.source_xy, source_mid_z)
        one_m_px = float(np.linalg.norm(px((self.st.source_xy[0] + 0.1, self.st.source_xy[1]), source_mid_z) - c0)) * 10.0
        r = self.radius_m * one_m_px

        out = {}
        for name, rng, xy, bin_z in (
            ("kit", cfg.green, self.st.kit_xy, kit_top_z),
            ("reject", cfg.blue_box, self.st.reject_xy, reject_top_z),
        ):
            f = detect_box(img, rng, px(xy, bin_z), r, 0.001)
            if f is None:
                notes.append(f"{name} box not found")
                out[name] = tuple(xy)
            else:
                out[name] = self.p2t.to_xy(f[0] / w, f[1] / h, z=bin_z, img_shape=shape)

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        crate_roi = _roi_mask((h, w), c0, 1.6 * self.radius_m * one_m_px + 0.12 * one_m_px)
        base_px = px((0.0, 0.0), 0.0)
        cv2.circle(crate_roi, (int(round(base_px[0])), int(round(base_px[1]))), int(round(0.16 * one_m_px)), 0, -1)
        counts: Counter = Counter()
        rect, reliable, crate_note = _find_crate_adaptive(hsv, crate_roi, cfg, one_m_px)
        if crate_note is not None:
            notes.append(crate_note)
        pieces: tuple[PieceTarget, ...] = ()
        if reliable:
            out["source"] = self.p2t.to_xy(rect[0][0] / w, rect[0][1] / h, z=source_floor_z, img_shape=shape)
            counts = count_pieces(img, rect, cfg)
            pieces = locate_pieces(img, rect, self.p2t, cfg, piece_z=piece_z)
        else:
            out["source"] = tuple(self.st.source_xy)
        return Scene(out["source"], out["kit"], out["reject"], counts, notes, reliable and not notes, pieces=pieces)


class WristCameraScene:
    """Count pieces from the wrist camera (`cam1`) while hovering over the grey box centre.

    Box centres come from `stations` (either measured in config/stations.json or discovered once at startup
    by `detect_bins_global` on `cam2`).
    """

    def __init__(self, cell, stations, cfg: VisionConfig | None = None, camera: str = "cam1") -> None:
        self.cell, self.st, self.cfg, self.camera = cell, stations, cfg or VisionConfig(), camera

    def grab(self) -> np.ndarray:
        import cv2

        arr = np.asarray(self.cell.image_array(self.camera))
        return arr if arr.ndim == 3 else cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)

    def observe(self) -> Scene:
        return self.observe_image(self.grab())

    def observe_image(self, img) -> Scene:
        counts, reliable, notes = count_pieces_wrist(img, self.cfg)
        return Scene(tuple(self.st.source_xy), tuple(self.st.kit_xy), tuple(self.st.reject_xy), counts, notes, reliable)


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
