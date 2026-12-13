#!/usr/bin/env python3
"""Closed-loop client: the UR3 cell's cameras + joints -> GR00T policy server (GPU box) -> servo.

Runs on the laptop (the only machine that can reach the cell gateway). The GR00T server runs on the
Brev inference box and is reached through an SSH tunnel (the server speaks plain ZMQ, no TLS):

    ssh -N -L 5555:127.0.0.1:5555 groot-inference          # keep open in another terminal
    export GROOT_API_TOKEN=...                              # printed on the box: cat ~/.groot_server_token
    uv run --with pyzmq --with msgpack --with msgpack-numpy python scripts/groot_policy_client.py --task "pick a blue terminal block and lift it" --dry-run

SAFETY (same rules as keyboard_teleop.py):
  * --dry-run (the DEFAULT) reads the cell and asks the policy but sends NOTHING to the arm.
  * --execute needs config/workspace_box.json (or --box), and asks "someone at the emergency stop?".
  * Every servo point is clamped: joint limits, per-step joint speed (MAX_JOINT_SPEED), distance from the
    arm (MAX_LEAD_RAD), and the tool must stay inside the workspace box. A batch that would leave the box,
    a policy action far from the arm, a server timeout or an arm that does not follow -> stop.
  * If this script dies, the cell's servo ends by itself within 1 s.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ur_kinematics as kin  # noqa: E402

CAM_OVERHEAD, CAM_WRIST = "cam2", "cam1"  # real cell names -> dataset keys overhead / wrist
IMG_W, IMG_H = 640, 480  # what the policy was trained on (cell dataset mode: 4:3 640x480)
CAM2_FULL_SENSOR_HW = (2840, 2840)  # Basler full sensor before dataset recording
CAM2_DATASET_ROI_WH = (2240, 1680)  # centred ROI the cell uses when recording episodes
MAX_JOINT_SPEED = 0.35  # rad/s per joint (the cell allows 0.5-1.0)
MAX_LEAD_RAD = np.radians(15)  # a servo point never more than this from the arm's current position
MAX_FIRST_SERVO_STEP_RAD = 0.09  # cell refuses a first servo target > 0.1 rad from the arm
MAX_FIRST_STEP_RAD = np.radians(10)  # the policy's first action farther than this from the state -> refuse
MAX_FOLLOW_ERR = 0.09  # rad: the arm lags the commands more than this -> stop (the cell refuses 0.1)
DEFAULT_GRIPPER_CLOSE_THRESHOLD = 0.30  # real ur3_strict holds blocks at 0.36..0.79 (open is 0.00..0.004)
DEFAULT_GRIPPER_OPEN_THRESHOLD = 0.15
DEFAULT_GROOT_SERVER = "127.0.0.1:5558"  # live groot-inference port (override with GROOT_SERVER or --server)
BOX_FILE = Path(__file__).resolve().parent.parent / "config" / "workspace_box.json"


def load_dotenv(path: Path | None = None) -> None:
    """Populate unset environment variables from a local .env file (never overwrites exported values)."""
    env_path = path or (Path(__file__).resolve().parent.parent / ".env")
    if not env_path.exists():
        return
    for raw in env_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            os.environ.setdefault(key, val)


class PolicyClient:
    """Minimal client for gr00t.policy.server_client.PolicyServer (same wire format: msgpack-numpy over ZMQ REQ),
    so the laptop does not need the torch-sized gr00t package. Only talk to your own server (through the tunnel)."""

    def __init__(self, host: str, port: int, timeout_ms: int = 15000, api_token: str | None = None):
        import zmq

        self.zmq, self.addr, self.timeout_ms, self.api_token = zmq, f"tcp://{host}:{port}", timeout_ms, api_token
        self.ctx = zmq.Context()
        self.sock = None
        self.last_error: str | None = None
        self._connect()

    def _connect(self):
        if self.sock is not None:
            try:
                self.sock.close(linger=0)
            except Exception:
                pass
        self.sock = self.ctx.socket(self.zmq.REQ)
        self.sock.setsockopt(self.zmq.LINGER, 0)
        self.sock.setsockopt(self.zmq.RCVTIMEO, self.timeout_ms)
        self.sock.setsockopt(self.zmq.SNDTIMEO, self.timeout_ms)
        self.sock.connect(self.addr)

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close(linger=0)
            except Exception:
                pass
            self.sock = None
        if self.ctx is not None:
            try:
                self.ctx.term()
            except Exception:
                pass
            self.ctx = None

    def __enter__(self) -> "PolicyClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def call(self, endpoint: str, data: dict | None = None):
        import msgpack
        import msgpack_numpy as mnp

        req = {"endpoint": endpoint}
        if data is not None:
            req["data"] = data
        if self.api_token:
            req["api_token"] = self.api_token
        try:
            self.sock.send(msgpack.packb(req, default=mnp.encode))
            resp = msgpack.unpackb(self.sock.recv(), object_hook=mnp.decode, raw=False)
        except self.zmq.error.Again:
            self._connect()
            raise
        except self.zmq.error.ZMQError:
            self._connect()
            raise
        if isinstance(resp, dict) and "error" in resp:
            raise RuntimeError(f"server error: {resp['error']}")
        return resp

    def ping(self) -> bool:
        self.last_error = None
        try:
            self.call("ping")
            return True
        except (self.zmq.error.ZMQError, RuntimeError) as exc:
            self.last_error = str(exc)
            return False

    def get_action(self, observation: dict, retries: int = 1):
        for attempt in range(retries + 1):
            try:
                out = self.call("get_action", {"observation": observation})
                return out[0], out[1]
            except self.zmq.error.Again:
                if attempt >= retries:
                    raise


def load_box(arg):
    if arg:
        return np.array(arg[:3]), np.array(arg[3:])
    if BOX_FILE.exists():
        d = json.loads(BOX_FILE.read_text())
        return np.array(d["min"]), np.array(d["max"])
    return None


def as_recorded(img_bgr: np.ndarray, width: int = IMG_W, height: int = IMG_H) -> np.ndarray:
    """Match cell_api's dataset recorder: centred aspect-preserving crop to width:height, then resize."""
    import cv2

    h, w = img_bgr.shape[:2]
    if w * height > h * width:
        keep = round(h * width / height)
        x0 = (w - keep) // 2
        img_bgr = img_bgr[:, x0 : x0 + keep]
    elif h * width > w * height:
        keep = round(w * height / width)
        y0 = (h - keep) // 2
        img_bgr = img_bgr[y0 : y0 + keep, :]
    if (img_bgr.shape[1], img_bgr.shape[0]) != (width, height):
        img_bgr = cv2.resize(img_bgr, (width, height), interpolation=cv2.INTER_AREA)
    return img_bgr


def format_camera_frame(img_bgr: np.ndarray, name: str, width: int = IMG_W, height: int = IMG_H) -> np.ndarray:
    """Bring a live BGR frame (full sensor or dataset mode) to the exact RGB (height, width, 3) view the VLA trained on."""
    import cv2

    arr = np.asarray(img_bgr)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if name == CAM_OVERHEAD and arr.shape[:2] == CAM2_FULL_SENSOR_HW:
        # Before a recording has switched cam2 into dataset mode, crop to the exact centred 2240x1680 ROI.
        cw, ch = CAM2_DATASET_ROI_WH
        x0 = (arr.shape[1] - cw) // 2
        y0 = (arr.shape[0] - ch) // 2
        arr = arr[y0 : y0 + ch, x0 : x0 + cw]
    arr = as_recorded(arr, width, height)
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB).astype(np.uint8)


def grab(cell, name: str) -> np.ndarray:
    return format_camera_frame(cell.image_array(name), name)


def gripper_01(cell, open_m=0.0946, closed_m=0.0007) -> float:
    """Gripper as 0 open .. 1 closed (the dataset convention); NaN width at idle -> open."""
    try:
        w = float(cell.gripper_state().get("width", float("nan")))
    except Exception:
        return 0.0
    if not np.isfinite(w):
        return 0.0
    return float(np.clip((open_m - w) / (open_m - closed_m), 0.0, 1.0))


def build_obs(cell, q: np.ndarray, grip: float, task: str) -> dict:
    # cell_api opens a fresh REQ socket per call, so grabbing both cameras in parallel saves ~0.2-0.3s per step.
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_oh = pool.submit(grab, cell, CAM_OVERHEAD)
        f_wr = pool.submit(grab, cell, CAM_WRIST)
        overhead = f_oh.result()
        wrist = f_wr.result()
    return {
        "video": {
            "overhead": overhead[None, None],
            "wrist": wrist[None, None],
        },
        "state": {
            "arm": np.asarray(q, dtype=np.float32)[None, None],
            "gripper": np.array([[[grip]]], dtype=np.float32),
        },
        "language": {"annotation.human.task_description": [[task]]},
    }


def to_servo(q_now, chunk, dt, joint_min, joint_max, box, offset):
    """Turn the first steps of an action chunk (abs joint targets, (K,6)) into a safe servo batch."""
    q_now = np.asarray(q_now, dtype=float)
    chunk = np.asarray(chunk, dtype=float)
    if chunk.ndim != 2 or chunk.shape[1] != 6 or len(chunk) == 0 or not np.isfinite(chunk).all():
        raise RuntimeError("invalid action chunk for servo")
    jmin = np.asarray(joint_min, dtype=float) + 0.02
    jmax = np.asarray(joint_max, dtype=float) - 0.02
    pts, prev = [], q_now.copy()
    max_step = min(MAX_JOINT_SPEED * dt, MAX_FIRST_SERVO_STEP_RAD)
    for i, tgt in enumerate(chunk):
        tgt = np.clip(tgt, jmin, jmax)
        lim = max_step if i == 0 else MAX_JOINT_SPEED * dt
        step = np.clip(tgt - prev, -lim, lim)
        nxt = prev + step
        nxt = q_now + np.clip(nxt - q_now, -MAX_LEAD_RAD, MAX_LEAD_RAD)
        if box is not None:
            p = kin.tcp(nxt, offset)[:3, 3]
            if np.any(p < box[0] - 0.005) or np.any(p > box[1] + 0.005):
                raise RuntimeError(f"the policy's path leaves the workspace box at {np.round(p, 3).tolist()}")
        pts.append(nxt)
        prev = nxt
    times = [dt * (i + 1) for i in range(len(pts))]
    return times, [p.tolist() for p in pts]


def with_hold_tail(times: list[float], pts: list[list[float]], hold_tail_s: float = 2.0, max_horizon_s: float = 2.9):
    """Append a stationary hold point so the cell's 1 s servo watchdog never fires during observe + get_action."""
    if hold_tail_s <= 0 or not times:
        return times, pts
    t_end = min(max_horizon_s, times[-1] + hold_tail_s)
    if t_end <= times[-1] + 1e-3:
        return times, pts
    return [*times, t_end], [*pts, pts[-1]]


def main() -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", required=True, help='one of the trained prompts, e.g. "pick a blue terminal block and lift it"')
    ap.add_argument("--server", default=os.environ.get("GROOT_SERVER", DEFAULT_GROOT_SERVER),
                    help="GR00T server host:port (through the SSH tunnel)")
    ap.add_argument("--host", default=os.environ.get("CELL_HOST"))
    ap.add_argument("--token", default=os.environ.get("CELL_TOKEN"), help="cell token (env CELL_TOKEN)")
    ap.add_argument("--timeout", type=float, default=15.0, help="GR00T request timeout in seconds")
    ap.add_argument("--hz", type=float, default=15.0, help="action rate the policy was trained at")
    ap.add_argument("--execution-horizon", type=int, default=8, help="steps of each chunk to run before re-planning")
    ap.add_argument("--max-steps", type=int, default=900, help="control steps before stopping")
    ap.add_argument("--close-threshold", type=float, default=DEFAULT_GRIPPER_CLOSE_THRESHOLD,
                    help="gripper 0..1 command above which to close (default 0.30 for real ur3_strict)")
    ap.add_argument("--box", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"))
    ap.add_argument("--execute", action="store_true", help="really move the arm (default: dry run)")
    ap.add_argument("--no-gripper", action="store_true", help="never send gripper commands")
    ap.add_argument("--log", default="groot_run.jsonl", help="one line per policy call (state, first actions)")
    args = ap.parse_args()
    if not args.host or not args.token:
        print("set CELL_HOST and CELL_TOKEN (or --host/--token)", file=sys.stderr)
        return 2

    from cell_api import Cell, CellError

    host, port = args.server.rsplit(":", 1)
    policy = PolicyClient(host=host, port=int(port), timeout_ms=int(args.timeout * 1000),
                          api_token=os.environ.get("GROOT_API_TOKEN"))
    if not policy.ping():
        detail = f" ({policy.last_error})" if policy.last_error else ""
        print(f"GR00T server at {args.server} did not answer{detail}: "
              f"check SSH tunnel (ssh -F ~/.brev/ssh_config -N -L {port}:127.0.0.1:{port} groot-inference) "
              f"and GROOT_API_TOKEN", file=sys.stderr)
        policy.close()
        return 1

    cell = Cell(args.host, args.token, timeout_s=10.0)
    caps = cell.capabilities()
    jmin, jmax = np.array(caps["joint_min"], dtype=float), np.array(caps["joint_max"], dtype=float)
    st = cell.state()
    if st["mode"] != "ready" and args.execute:
        print(f"robot mode is {st['mode']!r}, not ready", file=sys.stderr)
        policy.close()
        return 1
    box = load_box(args.box)
    if args.execute and box is None:
        policy.close()
        sys.exit("no workspace box: run scripts/measure_workspace.py first (or --box). Refusing to move the arm.")
    q = np.array(st["position"], dtype=float)
    offset = kin.tool_offset(q, st["tcp_pose"])
    if box is not None and args.execute:
        p0 = kin.tcp(q, offset)[:3, 3]
        if np.any(p0 < box[0] - 1e-3) or np.any(p0 > box[1] + 1e-3):
            policy.close()
            sys.exit(f"the tool at {np.round(p0, 3).tolist()} is outside the workspace box: move it inside first")

    dt = 1.0 / args.hz
    mode = "EXECUTE" if args.execute else "DRY RUN (nothing is sent to the arm)"
    print(f"{mode}; server: {args.server}; task: {args.task!r}; {args.hz:g} Hz, execute {args.execution_horizon} of each chunk")
    if args.execute and input("Someone at the emergency stop? Press Enter to start the servo, anything else + Enter quits: ").strip():
        policy.close()
        return 0

    log = open(args.log, "a")
    servo_on, step, grip_cmd = False, 0, 0.0
    try:
        while step < args.max_steps:
            t0 = time.monotonic()
            st = cell.state()
            if args.execute and st["mode"] != "ready":
                print(f"robot mode {st['mode']}: stopping")
                break
            q = np.array(st["position"], dtype=float)
            grip = gripper_01(cell)
            action, _ = policy.get_action(build_obs(cell, q, grip, args.task))
            arm = np.asarray(action["arm"])[0]  # (T, 6)
            gr = np.asarray(action["gripper"])[0, :, 0]  # (T,)
            if step == 0 and np.max(np.abs(arm[0] - q)) > MAX_FIRST_STEP_RAD:
                print(f"first policy action is {np.degrees(np.max(np.abs(arm[0] - q))):.0f} deg from the arm: "
                      "refusing (wrong action convention or an out-of-distribution scene?)")
                break
            K = min(args.execution_horizon, args.max_steps - step, len(arm))
            times, pts = to_servo(q, arm[:K], dt, jmin, jmax, box, offset)
            log.write(json.dumps({"t": time.time(), "q": q.tolist(), "grip": grip,
                                  "arm_first": arm[0].tolist(), "arm_last": arm[K - 1].tolist(),
                                  "grip_first": float(gr[0]), "grip_last": float(gr[K - 1]),
                                  "lat_s": time.monotonic() - t0}) + "\n")
            log.flush()
            if args.execute:
                if not servo_on:
                    cell.servo_start()
                    servo_on = True
                exec_dt = times[-1]
                s_times, s_pts = with_hold_tail(times, pts)
                cell.servo(s_times, s_pts)
                time.sleep(exec_dt)
                if not args.no_gripper:
                    want = float(gr[min(K - 1, len(gr) - 1)])
                    if want >= args.close_threshold and grip_cmd < 0.5:
                        cell.servo([2.9], [pts[-1]])
                        cell.gripper_close()
                        grip_cmd = 1.0
                    elif want <= DEFAULT_GRIPPER_OPEN_THRESHOLD and grip_cmd > 0.5:
                        cell.servo([2.9], [pts[-1]])
                        cell.gripper_open()
                        grip_cmd = 0.0
                st = cell.state()
                if np.max(np.abs(np.array(st["position"]) - np.array(pts[-1]))) > MAX_FOLLOW_ERR * 2:
                    print("the arm does not follow the commands: stopping")
                    break
            else:
                print(f"step {step:3d} lat {time.monotonic() - t0:5.2f}s  q {np.round(q, 2).tolist()}  "
                      f"-> first {np.round(arm[0], 2).tolist()}  grip {float(gr[0]):.2f}..{float(gr[K - 1]):.2f}")
            step += K
    except KeyboardInterrupt:
        print("\nCtrl-C: stopping the arm")
        if args.execute:
            try:
                print(cell.stop())
            except CellError as e:
                print(e)
    except (CellError, RuntimeError) as e:
        print(f"\nnot done: {e}")
    finally:
        if servo_on:
            try:
                print(cell.servo_stop())
            except CellError:
                pass
        policy.close()
        log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
