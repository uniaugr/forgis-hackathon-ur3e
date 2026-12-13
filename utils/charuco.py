"""Local lens and hand-eye calibration. A_from_B maps B coordinates into A, in metres."""
import cv2
import numpy as np

from utils.ur_kinematics import pose_to_T

BOARDS = {
    "cam1": dict(squares=[5, 7], square_mm=30, marker_mm=22, dictionary="DICT_4X4_50"),
    "cam2": dict(squares=[5, 7], square_mm=13.2, marker_mm=9.9, dictionary="DICT_4X4_50"),
}
LEGACY_CAM2 = dict(BOARDS["cam2"], squares=[7, 5])
MIN_CORNERS = 12
HOLDOUT = 3
MIN_VIEWS = 12 + HOLDOUT


def make_board(spec):
    a = cv2.aruco
    dictionary = a.getPredefinedDictionary(getattr(a, spec["dictionary"]))
    return a.CharucoBoard(tuple(spec["squares"]), spec["square_mm"] / 1000,
                          spec["marker_mm"] / 1000, dictionary)


def make_detector(camera):
    board = make_board(BOARDS[camera])
    if camera == "cam1":
        return cv2.aruco.CharucoDetector(board)
    # On 2240-wide cam2 frames the default 0.03 threshold filters markers
    # smaller than ~17 px per side before decoding them.
    params = cv2.aruco.DetectorParameters()
    params.minMarkerPerimeterRate = 0.009
    params.adaptiveThreshWinSizeStep = 4
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    charuco = cv2.aruco.CharucoParameters()
    charuco.tryRefineMarkers = True
    return cv2.aruco.CharucoDetector(board, charuco, params)


def _pass(detector, gray):
    corners, ids, outlines, markers = detector.detectBoard(gray)
    if ids is None:
        corners, ids = np.empty((0, 2), np.float32), np.empty(0, np.int32)
    valid = [] if markers is None else [quad.reshape(4, 2) for quad, marker in zip(outlines, markers.flatten())
                                       if 0 <= marker < 17]
    return corners.reshape(-1, 2), ids.flatten(), np.asarray(valid, dtype=np.float32)


def detect_details(detector, image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, markers = _pass(detector, gray)
    if len(ids) >= 20 or not np.isclose(detector.getBoard().getSquareLength(), BOARDS["cam2"]["square_mm"] / 1000):
        return corners, ids, markers
    if not len(markers):
        # Recover weak black/white contrast without modifying the saved image.
        enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 12)).apply(gray)
        corners, ids, markers = _pass(detector, enhanced)
        if not len(markers) or len(ids) >= 20:
            return corners, ids, markers

    # Retry only the area around the detected markers. Keep coordinates in
    # the original sensor frame, including OpenCV's half-pixel resize offset.
    side = np.median(np.linalg.norm(markers - np.roll(markers, 1, axis=1), axis=2))
    pad = int(6 * side)
    x, y, w, h = cv2.boundingRect(markers.reshape(-1, 2))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    crop = gray[y0:y+h+pad, x0:x+w+pad]
    if max(crop.shape) <= 1000:
        big = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        pts, indices, quads = _pass(detector, big)
        if len(indices) > len(ids):
            offset = np.array([x0, y0], dtype=np.float32) - 0.25
            return pts / 2 + offset, indices, quads / 2 + offset
    return corners, ids, markers


def detect(detector, image):
    return detect_details(detector, image)[:2]


def tcp(pose):
    pose = np.asarray(pose, dtype=float)
    if (pose.shape != (7,) or not np.isfinite(pose).all()
            or not np.isclose(np.linalg.norm(pose[3:]), 1, atol=0.01)):
        raise ValueError("Invalid base-frame TCP pose")
    return pose_to_T(pose)


def distance(a, b):
    delta = np.linalg.inv(a) @ b
    return (float(np.linalg.norm(delta[:3, 3]) * 1000),
            float(np.degrees(np.linalg.norm(cv2.Rodrigues(delta[:3, :3])[0]))))


def transform(r, t):
    matrix = np.eye(4)
    matrix[:3, :3] = r
    matrix[:3, 3] = np.asarray(t).reshape(3)
    return matrix


def board_pose(obj, img, K, dist):
    ok, rv, t = cv2.solvePnP(obj, img, K, dist)
    if not ok or t.ravel()[2] <= 0:
        raise ValueError("Could not estimate board pose")
    projected = cv2.projectPoints(obj, rv, t, K, dist)[0].reshape(-1, 2)
    rms = np.sqrt(np.mean(np.sum((img - projected)**2, axis=1)))
    return transform(cv2.Rodrigues(rv)[0], t), float(rms)


def hand_eye(poses, boards, camera):
    # Wrist: base_from_tcp @ tcp_from_camera @ camera_from_board = base_from_board.
    # Fixed: tcp_from_base @ base_from_camera @ camera_from_board = tcp_from_board.
    robot = poses if camera == "cam1" else [np.linalg.inv(p) for p in poses]
    train = robot[:-HOLDOUT]
    rotations = [cv2.Rodrigues(train[0][:3, :3].T @ p[:3, :3])[0].ravel() for p in train]
    if np.linalg.svd(rotations, compute_uv=False)[1] < np.deg2rad(10):
        raise ValueError("Insufficient rotation diversity. Tilt about at least two different axes.")
    targets = boards[:-HOLDOUT]
    r, t = cv2.calibrateHandEye(
        [p[:3, :3] for p in train], [p[:3, 3] for p in train],
        [p[:3, :3] for p in targets], [p[:3, 3] for p in targets],
        method=cv2.CALIB_HAND_EYE_PARK)
    if not np.isfinite(r).all() or not np.isfinite(t).all() or not np.isclose(np.linalg.det(r), 1):
        raise ValueError("Degenerate hand-eye solution. Collect more varied poses.")
    extrinsic = transform(r, t)
    anchors = np.array([p @ extrinsic @ b for p, b in zip(robot, boards)])
    # Fit the stationary board transform on training views only.
    u, _, vt = np.linalg.svd(anchors[:-HOLDOUT, :3, :3].mean(axis=0))
    mean_r = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    reference = transform(mean_r, anchors[:-HOLDOUT, :3, 3].mean(axis=0))
    errors = [distance(reference, anchor) for anchor in anchors]
    return extrinsic, errors


def solve(session):
    camera = session["camera"]
    samples = session["samples"]
    # Replay previous cam2 sessions with the exact target recorded at capture.
    spec = session["board"]
    allowed = {"cam1": [BOARDS["cam1"]], "cam2": [BOARDS["cam2"], BOARDS["cam1"], LEGACY_CAM2]}
    if spec not in allowed.get(camera, []):
        raise ValueError("Unexpected camera or board")
    if len(samples) < MIN_VIEWS:
        raise ValueError(f"Capture at least {MIN_VIEWS} views including {HOLDOUT} validation views")
    size = tuple(session["image_size"])
    points = make_board(spec).getChessboardCorners().reshape(-1, 3)
    poses, objects, images = [], [], []
    for sample in samples:
        ids = np.asarray(sample["ids"], dtype=np.int32)
        corners = np.asarray(sample["corners"], dtype=np.float32)
        if (ids.ndim != 1 or len(ids) < MIN_CORNERS or len(np.unique(ids)) != len(ids)
                or ids.min() < 0 or ids.max() >= len(points) or corners.shape != (len(ids), 2)
                or not np.isfinite(corners).all() or np.any(corners < 0) or np.any(corners >= size)):
            raise ValueError("Invalid corner IDs or pixel coordinates")
        poses.append(tcp(sample["tcp_pose"]))
        objects.append(points[ids])
        images.append(corners)
    rms, K, dist, _, _ = cv2.calibrateCamera(objects[:-HOLDOUT], images[:-HOLDOUT], size, None, None)
    if not np.isfinite(K).all() or not np.isfinite(dist).all() or not np.isfinite(rms):
        raise ValueError("Invalid lens solution")
    boards, pixel_errors = zip(*(board_pose(obj, img, K, dist) for obj, img in zip(objects, images)))
    X, errors = hand_eye(poses, boards, camera)
    frame = "tcp" if camera == "cam1" else "base"
    views = [dict(rms_px=px, translation_mm=mm, rotation_deg=deg)
             for px, (mm, deg) in zip(pixel_errors, errors)]
    return dict(camera=camera, board=spec, image_size=list(size), camera_matrix=K.tolist(),
                distortion_model="opencv_k1_k2_p1_p2_k3", distortion=dist.flatten().tolist(),
                **{f"{frame}_from_camera": X.tolist()}, translation_units="m",
                train_rms_px=float(rms), training=views[:-HOLDOUT], validation=views[-HOLDOUT:])
