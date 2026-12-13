"""Calibrate a UR3 camera locally with ChArUco observations and TCP poses."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from cell_api import Cell, CellError, NoAnswer, Unreachable

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from utils import charuco as cal
from utils.cell_config import DEFAULT_HOST, read_cell_token

CAMERAS = {"wrist": "cam1", "fixed": "cam2", "cam1": "cam1", "cam2": "cam2"}


def guide(camera):
    spec = cal.BOARDS[camera]
    cols, rows = spec["squares"]
    setup = ("Wrist: fix the board flat on the table. Move the camera with the wrist."
             if camera == "cam1" else
             "Fixed: clamp the board rigidly in the gripper. Move the board with the arm.")
    print(f"""{camera} | {setup}
Use {cols} x {rows} squares, {spec['square_mm']} mm square, {spec['marker_mm']} mm marker, {spec['dictionary']}.
1. Keep the board mount unchanged. Move manually between views.
2. Hold still for a second. Press SPACE for a fresh sample. U removes the last.
3. Cover centre, edges and corners at several distances. Tilt about two axes.
4. Capture at least {cal.MIN_VIEWS} views. Reserve the last {cal.HOLDOUT} distinct poses for validation.
5. Press S to finish and solve locally. Q or Esc exits without solving.
C toggles the gripper before sampling. Support the board before opening.
Only --freedrive enables manual guidance. See docs/camera_calibration.md.""")


@contextmanager
def guidance(cell, enabled):
    if not enabled:
        yield
        return
    if cell.jog_status()["on"] or cell.record_status()["recorder"]["recording"]:
        raise RuntimeError("End jogging and recording first.")
    state = cell.state()
    if state["mode"] != "ready" or state["moving"] is not False:
        raise RuntimeError("Arm must be ready and stationary before freedrive.")
    release = True
    try:
        try:
            cell.freedrive(True)
        except CellError as exc:
            release = isinstance(exc, NoAnswer) and not isinstance(exc, Unreachable)
            raise
        print("Freedrive ON. Support the arm until freedrive is confirmed off.", flush=True)
        yield
    finally:
        if release:
            try:
                cell.freedrive(False)
                print("Freedrive OFF.")
            except CellError as exc:
                raise RuntimeError(f"Cannot confirm freedrive off. Support arm and check pendant. {exc}") from exc


def check_still(before, after):
    for state in (before, after):
        if state.get("moving") is not False or not 0 <= state.get("age_s", 0) < 0.25:
            raise ValueError("Arm moving or state stale. Hold still and retry.")
    mm, angle = cal.distance(cal.tcp(before["tcp_pose"]), cal.tcp(after["tcp_pose"]))
    if mm > 0.5 or angle > 0.2:
        raise ValueError("TCP changed during capture. Hold still and retry.")


def read_frame(images, camera, pose_cell=None):
    """Retry an image timeout once. Each attempt gets its own pose bracket."""
    for attempt in range(2):
        if pose_cell is not None:
            try:
                before = pose_cell.state()
            except NoAnswer as exc:
                raise RuntimeError(f"TCP read before {camera} capture failed: {exc}") from exc
        try:
            image = images.image_array(camera)
        except NoAnswer as exc:
            if attempt:
                raise RuntimeError(f"{camera} image failed twice: {exc}") from exc
            print(f"{camera} image timeout: {exc}. Retrying once.", flush=True)
            continue
        if pose_cell is None:
            return image
        try:
            after = pose_cell.state()
        except NoAnswer as exc:
            raise RuntimeError(f"TCP read after {camera} capture failed: {exc}") from exc
        return image, before, after


def sample(cell, camera, detector, size, samples, images=None):
    image, before, after = read_frame(images if images is not None else cell, camera, cell)
    check_still(before, after)
    if image is None or image.shape[1::-1] != size:
        raise ValueError("Missing frame or resolution changed. Check the camera mode.")
    corners, ids = cal.detect(detector, image)
    if len(ids) < cal.MIN_CORNERS:
        raise ValueError(f"Only {len(ids)} of 24 corners found. Show more of the board.")
    pose = cal.tcp(after["tcp_pose"])
    for old in samples:
        mm, angle = cal.distance(cal.tcp(old["tcp_pose"]), pose)
        if mm < 5 and angle < 3:
            raise ValueError("Very similar TCP pose already recorded. Change angle or position.")
    return dict(tcp_pose=after["tcp_pose"], corners=corners.tolist(), ids=ids.tolist())


def write_json(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


class WindowClosed(Exception):
    pass


def window_key(title, delay):
    key = cv2.waitKey(delay) & 255
    if key in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
        raise WindowClosed
    return key


def wait_for(future, title):
    # Keep Qt responsive while the gateway transfers a frame or checks the TCP.
    while not future.done():
        window_key(title, 30)
    return future.result()


def preview(cell, camera, detector):
    image = read_frame(cell, camera)
    if image is None:
        raise RuntimeError("No camera frame")
    size = image.shape[1::-1]
    corners, ids, markers = cal.detect_details(detector, image)
    if len(markers):
        cv2.polylines(image, [np.rint(m).astype(np.int32) for m in markers], True, (0, 200, 255), 2)
    if len(ids):
        cv2.aruco.drawDetectedCornersCharuco(image, corners.reshape(-1, 1, 2), ids.reshape(-1, 1))
    scale = min(1100 / size[0], 780 / size[1])
    frame = cv2.resize(image, None, fx=scale, fy=scale)
    count = f"{len(markers)} markers   {len(ids)}/24 corners"
    if len(ids) < cal.MIN_CORNERS:
        count += "   NEED 12"
    return size, count, cv2.copyMakeBorder(frame, 82, 0, 0, 0, cv2.BORDER_CONSTANT)


def show(title, frame, camera, count, views, message):
    for y, text in enumerate([f"{camera}  {count}   {views} views",
                              "C grip | Space capture | U undo | S solve | Q exit", message]):
        cv2.putText(frame, text, (8, 22 + 26*y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (80, 240, 180), 1, cv2.LINE_AA)
    cv2.imshow(title, frame)


def toggle_gripper(cell, camera, samples):
    if camera == "cam2" and samples:
        return "Gripper locked to preserve board pose. Undo all views or restart."
    state = cell.gripper_state()
    if state.get("busy"):
        return "Gripper busy"
    width = state.get("width")
    if state.get("grip_detected") or (width is not None and width <= 0.001):
        cell.gripper_open()
        return "Gripper opened"
    if width is None or not np.isfinite(width):
        return "Unknown gripper position"
    cell.gripper_close()
    return "Gripper close completed"


def load_samples(path, camera, size):
    previous = json.loads(path.read_text())
    if previous["camera"] != camera or previous["board"] != cal.BOARDS[camera]:
        raise ValueError("Cannot resume with a different camera or board.")
    if tuple(previous["image_size"]) != size:
        raise ValueError("Cannot resume with a different image resolution.")
    samples = previous["samples"]
    if not isinstance(samples, list):
        raise ValueError("Invalid session samples.")
    return samples


def capture(cell, camera, freedrive, path, *, images=None, resume=None):
    images = cell if images is None else images
    detector = cal.make_detector(camera)
    title = f"ChArUco | {camera}"
    # Do not block the Qt event loop with terminal input. Test the camera and
    # display before releasing the arm, and confirm readiness again at release.
    if freedrive:
        if not sys.stdin.isatty():
            raise RuntimeError("Freedrive requires an interactive terminal.")
        prompt = "Support the arm and have someone at the emergency stop. Type go for freedrive: "
        if input(prompt).strip() != "go":
            raise RuntimeError("Freedrive cancelled")
    print("Opening camera. Freedrive is not enabled by this script yet.", flush=True)
    size, count, frame = preview(images, camera, detector)
    samples = load_samples(resume, camera, size) if resume else []
    if resume:
        print(f"Loaded {len(samples)} samples. New captures go to a separate session.")
    session = dict(camera=camera, board=cal.BOARDS[camera], samples=samples, image_size=size)
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, 1000, 750)
    message = "Hold still before capture"
    try:
        show(title, frame, camera, count, len(samples), "Checking camera and window...")
        window_key(title, 100)
        with ThreadPoolExecutor(max_workers=1) as pool, guidance(cell, freedrive):
            while True:
                future = pool.submit(preview, images, camera, detector)
                key = -1
                while not future.done():
                    event = window_key(title, 30)
                    if event in (32, ord("u"), ord("s"), ord("c"), ord("C")):
                        key = event
                current_size, count, frame = future.result()
                if current_size != size:
                    raise RuntimeError("Camera resolution changed. Start a new session.")
                show(title, frame, camera, count, len(samples), message)
                event = window_key(title, 40)
                if key == -1:
                    key = event
                if key in (ord("c"), ord("C")):
                    message = wait_for(pool.submit(toggle_gripper, cell, camera, samples), title)
                    print(message, flush=True)
                elif key == ord("s"):
                    if len(samples) >= cal.MIN_VIEWS:
                        return session
                    message = f"Need at least {cal.MIN_VIEWS} views"
                elif key == ord("u") and samples:
                    samples.pop()
                    message = "Removed last sample"
                    write_json(path, session)
                elif key == 32:
                    try:
                        samples.append(wait_for(pool.submit(sample, cell, camera, detector, size, samples, images), title))
                        message = f"Saved view {len(samples)}"
                        write_json(path, session)
                    except ValueError as exc:
                        message = str(exc)
                    print(message, flush=True)
    except WindowClosed:
        return None
    finally:
        cv2.destroyAllWindows()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera", choices=CAMERAS, required=True)
    p.add_argument("--host", default=os.getenv("CELL_HOST", DEFAULT_HOST))
    p.add_argument("--resume", type=Path, metavar="SESSION",
                   help="Continue a saved session only if board mounting and camera setup are unchanged")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--freedrive", action="store_true", help="Enable hand guidance after confirmation")
    mode.add_argument("--guide", action="store_true", help="Show instructions offline")
    mode.add_argument("--solve", type=Path, metavar="SESSION", help="Solve a saved session offline")
    args = p.parse_args(argv)
    if args.resume and (args.solve or args.guide):
        p.error("--resume is only for capture")
    camera = CAMERAS[args.camera]
    if args.guide:
        guide(camera)
        return 0
    try:
        if args.solve:
            path = args.solve
            session = json.loads(path.read_text())
            if session["camera"] != camera:
                raise ValueError("Camera does not match session")
        else:
            guide(camera)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            path = ROOT / "captures" / "calibration" / camera / stamp / "session.json"
            print(f"Session after first capture: {path}", flush=True)
            if args.resume:
                print("Resume only if the board attachment, camera mount, crop and TCP are unchanged.")
            token = read_cell_token()
            cell = Cell(args.host, token, timeout_s=5)
            images = Cell(args.host, token, timeout_s=15)
            session = capture(cell, camera, args.freedrive, path, images=images, resume=args.resume)
            if session is None:
                return 0
        result = cal.solve(session)
        output = path.with_name("calibration.json")
        if output.resolve() == path.resolve():
            raise ValueError("Choose a session.json input")
        write_json(output, result)
        print(f"Training RMS {result['train_rms_px']:.3f} px")
        for i, view in enumerate(result["validation"], 1):
            print(f"Validation {i}: {view['rms_px']:.3f} px, {view['translation_mm']:.2f} mm, "
                  f"{view['rotation_deg']:.2f} deg")
        print(f"Local candidate: {output}\nReview validation errors before use. Nothing deployed.")
        return 0
    except (CellError, RuntimeError, ValueError, KeyError, TypeError, OSError, cv2.error) as exc:
        print(f"Calibration stopped: {exc}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        return 130


if __name__ == "__main__":
    sys.exit(main())
