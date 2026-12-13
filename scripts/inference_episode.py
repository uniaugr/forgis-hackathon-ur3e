"""Preview or record a GR00T grasp using the deployed UR3 policy over Brev SSH."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import select
import shlex
import subprocess
import sys
import time

import cv2
import numpy as np
from cell_api import Cell, CellError

if not __package__:  # Support direct invocation from any working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.cell_config import DEFAULT_HOST, read_cell_token
from utils.episode_recorder import EpisodeRecorder
from utils.groot_picker import ACTION_WINDOW, MIN_AHEAD, STEP, STEPS, GrootPicker, Workspace, joints
from scripts.record_episode import move_to_grasp_home, select_grasp_name, select_grasp_outcome

JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
OPEN, CLOSED = 0.0946, 0.0007  # UR3_1 jaw widths (m), training convention 0=open, 1=closed
CAMERAS = {"overhead": "cam2", "wrist": "cam1"}


def reply(process, timeout):
    if not select.select([process.stdout], [], [], timeout)[0]:
        raise TimeoutError("GR00T response timed out")
    line = process.stdout.readline()
    if not line:
        raise RuntimeError("GR00T SSH bridge closed. Check the SSH alias and remote server.")
    return json.loads(line)


@contextmanager
def connect(host, port):
    source = (Path(__file__).resolve().parents[1] / "utils" / "groot_bridge.py").read_text()
    command = f'cd "$HOME/Isaac-GR00T" && exec .venv/bin/python -u -c {shlex.quote(source)} {port}'
    process = subprocess.Popen(
        ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=8", "-oServerAliveInterval=5",
         "-oServerAliveCountMax=2", "--", host, command],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        if reply(process, 60) != {"ready": True}:
            raise RuntimeError("Unexpected policy handshake")

        def request(payload):
            process.stdin.write(json.dumps(payload) + "\n")
            process.stdin.flush()
            return reply(process, 18)

        yield request
    finally:
        process.stdin.close()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()


def camera_frame(cell, name):
    # Reuse the gateway JPEG when already at training size. Keep the recorded
    # orientation of both cameras, including the wrist (the viewer rotates it).
    jpeg = cell.image(name)
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"No decoded image from {name}")
    h, w = image.shape[:2]
    if (w, h) == (640, 480):
        return base64.b64encode(jpeg).decode("ascii")
    # The Basler's dataset mode uses a smaller ROI than a generic 4:3 crop.
    if name == CAMERAS["overhead"] and (w, h) == (2840, 2840):
        image = image[580:2260, 300:2540]
        h, w = image.shape[:2]
    cw, ch = min(w, round(h * 4 / 3)), min(h, round(w * 3 / 4))
    x, y = (w - cw) // 2, (h - ch) // 2
    image = cv2.resize(image[y:y+ch, x:x+cw], (640, 480), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError(f"Cannot encode {name}")
    return base64.b64encode(buf).decode("ascii")


def predict(cell, pool, request, prompt, *, preview=False):
    at = time.monotonic()
    frames = {key: pool.submit(camera_frame, cell, cam) for key, cam in CAMERAS.items()}
    jaw = pool.submit(cell.gripper_state)
    state = cell.state()
    q = joints(state, preview=preview)
    width = float(jaw.result()["width"])
    if not math.isfinite(width):
        raise ValueError("Cell has no measured gripper width")
    images = {name: frame.result() for name, frame in frames.items()}
    captured = time.monotonic()
    action = request(dict(images=images, joints=q.tolist(),
                          closure=float(np.clip((OPEN-width)/(OPEN-CLOSED), 0, 1)), prompt=prompt))
    answered = time.monotonic()
    arm = np.asarray(action["arm"], dtype=float)
    grip = np.asarray(action["gripper"], dtype=float)
    if arm.shape != (1, STEPS, 6) or grip.shape != (1, STEPS, 1):
        raise ValueError(f"Unexpected action shapes {arm.shape}, {grip.shape}")
    if not np.isfinite(arm).all() or not np.isfinite(grip).all():
        raise ValueError("Nonfinite policy action")
    # The previous batch may still move the arm during inference. Rate-limit
    # the next batch from a fresh position and include this read in preview.
    current = joints(cell.state(), preview=preview)
    if preview:
        print(f"Cell mode {state.get('mode')}: capture {captured-at:.3f} s, "
              f"SSH + policy {answered-captured:.3f} s, state refresh {time.monotonic()-answered:.3f} s",
              flush=True)
    return at, current, arm[0], grip[0, :, 0]


def preview_policy(cell, pool, request, prompt):
    for _ in range(2):  # discard the cold prediction and measure a warm one
        at, q, targets, _ = predict(cell, pool, request, prompt, preview=True)
        elapsed = time.monotonic() - at
        fresh = sum((k + 1) * STEP > elapsed + MIN_AHEAD for k in range(len(targets)))
        print(f"Preview: {len(targets)} targets, {fresh} still timely, {elapsed:.3f} s elapsed, "
              f"first target {np.degrees(abs(targets[0]-q).max()):.1f} degrees from current joints")
    if not fresh:
        raise RuntimeError("Warm prediction expired. Check camera and Brev latency before running.")


def stop_requested(wait):
    if select.select([sys.stdin], [], [], wait)[0]:
        input()
        return True
    return False


def checked_home(cell, workspace):
    state = cell.state()
    joints(state)
    workspace.check_home_path(state)
    move_to_grasp_home(cell)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default=os.getenv("CELL_HOST", DEFAULT_HOST))
    p.add_argument("--server", default="groot-inference", help="Brev SSH alias")
    p.add_argument("--port", type=int, default=5558, help="Policy port on the remote loopback interface")
    p.add_argument("--color", choices=("blue", "black", "brown"))
    p.add_argument("--execute", action="store_true", help="Move to Grasp Home and record a real inference episode")
    p.add_argument("--seconds", type=float, default=20, help="Maximum inference time (default 20 seconds)")
    p.add_argument("--max-delta-deg", type=float, default=10,
                   help="Maximum excursion from the starting pose per joint (default 10 degrees)")
    p.add_argument("--box", nargs=6, type=float, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                   help="Measured TCP bounds in base-frame metres (default config/workspace_box.json)")
    p.add_argument("--execution-horizon", type=int, default=8, choices=range(1, STEPS + 1),
                   help="Maximum timely steps per prediction (default 8)")
    p.add_argument("--close-threshold", type=float, default=0.30,
                   help="Predicted closure triggering a grasp (default 0.30)")
    args = p.parse_args()
    if not 0 < args.close_threshold <= 1:
        p.error("--close-threshold must be in (0, 1]")
    if not (0 < args.seconds < math.inf and 0 < args.max_delta_deg <= 180 and 0 < args.port < 65536):
        p.error("Invalid duration, joint excursion, or port")
    if args.execute and not sys.stdin.isatty():
        p.error("Run --execute in an interactive terminal")
    workspace = Workspace.load(args.box) if args.execute else None
    color = args.color or select_grasp_name()
    prompt = f"pick a {'beige' if color == 'brown' else color} terminal block and lift it"
    cell = Cell(args.host, read_cell_token(), timeout_s=5)
    # One policy worker, two cameras, gripper state, and a nonblocking gripper command.
    with connect(args.server, args.port) as request, ThreadPoolExecutor(max_workers=5) as pool:
        caps = cell.capabilities()
        if caps["joint_names"] != JOINTS or "servo" not in caps["commands"]:
            raise ValueError("Cell joint order or servo capability does not match this checkpoint")
        preview_policy(cell, pool, request, prompt)
        if not args.execute:
            return
        rec = EpisodeRecorder(cell)
        if cell.jog_status()["on"] or rec.status()["recorder"]["recording"]:
            raise ValueError("Finish the active jog or recording before inference")
        if input("Check the path to Grasp Home and have someone at the e-stop. Type go: ").strip() != "go":
            return
        checked_home(cell, workspace)
        print(cell.gripper_open())
        request({"reset": True})
        at, start, targets, _ = predict(cell, pool, request, prompt)
        if time.monotonic() - at >= ACTION_WINDOW:
            raise RuntimeError("Grasp Home prediction expired before recording")
        if abs(targets[0] - start).max() > math.radians(10):
            raise ValueError("First prediction exceeds 10 degrees from the observed arm")
        request({"reset": True})
        with rec.recording(color, select_outcome=select_grasp_outcome):
            picker = GrootPicker(cell, caps, workspace, pool, lambda: predict(cell, pool, request, prompt),
                                 stop_requested, delta=math.radians(args.max_delta_deg),
                                 horizon=args.execution_horizon, threshold=args.close_threshold)
            print("Inference active. Press Enter to finish or Ctrl-C to abort.", flush=True)
            print(picker.pick(args.seconds))
        checked_home(cell, workspace)
        print(cell.gripper_open())


if __name__ == "__main__":
    try:
        main()
    except (CellError, RuntimeError, OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
        sys.exit(f"Inference stopped: {exc}")
    except (KeyboardInterrupt, EOFError):
        sys.exit(130)
