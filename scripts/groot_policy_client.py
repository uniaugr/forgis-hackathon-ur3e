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
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ur_kinematics as kin  # noqa: E402

CAM_OVERHEAD, CAM_WRIST = "cam2", "cam1"  # real cell names -> dataset keys overhead / wrist
IMG_W, IMG_H = 640, 480  # what the policy was trained on (sim data)
MAX_JOINT_SPEED = 0.35  # rad/s per joint (the cell allows 0.5)
MAX_LEAD_RAD = np.radians(15)  # a servo point never more than this from the arm's current position
MAX_FIRST_STEP_RAD = np.radians(10)  # the policy's first action farther than this from the state -> refuse
MAX_FOLLOW_ERR = 0.09  # rad: the arm lags the commands more than this -> stop (the cell refuses 0.1)
BOX_FILE = Path(__file__).resolve().parent.parent / "config" / "workspace_box.json"


class PolicyClient:
    """Minimal client for gr00t.policy.server_client.PolicyServer (same wire format: msgpack-numpy over ZMQ REQ),
    so the laptop does not need the torch-sized gr00t package. Only talk to your own server (through the tunnel)."""

    def __init__(self, host: str, port: int, timeout_ms: int = 5000, api_token: str | None = None):
        import zmq

        self.zmq, self.addr, self.timeout_ms, self.api_token = zmq, f"tcp://{host}:{port}", timeout_ms, api_token
        self.ctx = zmq.Context()
        self._connect()

    def _connect(self):
        self.sock = self.ctx.socket(self.zmq.REQ)
        self.sock.setsockopt(self.zmq.LINGER, 0)
        self.sock.setsockopt(self.zmq.RCVTIMEO, self.timeout_ms)
        self.sock.setsockopt(self.zmq.SNDTIMEO, self.timeout_ms)
        self.sock.connect(self.addr)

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
        if isinstance(resp, dict) and "error" in resp:
            raise RuntimeError(f"server error: {resp['error']}")
        return resp

    def ping(self) -> bool:
        try:
            self.call("ping")
            return True
        except self.zmq.error.ZMQError:
            return False

    def get_action(self, observation: dict):
        out = self.call("get_action", {"observation": observation})
        return out[0], out[1]


def load_box(arg):
    if arg:
        return np.array(arg[:3]), np.array(arg[3:])
    if BOX_FILE.exists():
        d = json.loads(BOX_FILE.read_text())
        return np.array(d["min"]), np.array(d["max"])
    return None


def grab(cell, name: str) -> np.ndarray:
    import cv2

    img = cv2.cvtColor(np.asarray(cell.image_array(name)), cv2.COLOR_BGR2RGB)  # cell_api gives BGR
    return cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA).astype(np.uint8)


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
    return {
        "video": {
            "overhead": grab(cell, CAM_OVERHEAD)[None, None],
            "wrist": grab(cell, CAM_WRIST)[None, None],
        },
        "state": {
            "arm": q.astype(np.float32)[None, None],
            "gripper": np.array([[[grip]]], dtype=np.float32),
        },
        "language": {"annotation.human.task_description": [[task]]},
    }


def to_servo(q_now, chunk, dt, joint_min, joint_max, box, offset):
    """Turn the first steps of an action chunk (abs joint targets, (K,6)) into a safe servo batch."""
    pts, prev = [], q_now.copy()
    for tgt in chunk:
        tgt = np.clip(tgt, joint_min + 0.02, joint_max - 0.02)
        step = np.clip(tgt - prev, -MAX_JOINT_SPEED * dt, MAX_JOINT_SPEED * dt)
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", required=True, help='one of the trained prompts, e.g. "pick a blue terminal block and lift it"')
    ap.add_argument("--server", default="127.0.0.1:5555", help="GR00T server (through the SSH tunnel)")
    ap.add_argument("--host", default=os.environ.get("CELL_HOST"))
    ap.add_argument("--token", default=os.environ.get("CELL_TOKEN"), help="cell token (env CELL_TOKEN)")
    ap.add_argument("--hz", type=float, default=15.0, help="action rate the policy was trained at")
    ap.add_argument("--execution-horizon", type=int, default=8, help="steps of each chunk to run before re-planning")
    ap.add_argument("--max-steps", type=int, default=300, help="control steps before stopping")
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
    policy = PolicyClient(host=host, port=int(port), timeout_ms=5000, api_token=os.environ.get("GROOT_API_TOKEN"))
    if not policy.ping():
        print("GR00T server does not answer: is the SSH tunnel up and the server running?", file=sys.stderr)
        return 1

    cell = Cell(args.host, args.token, timeout_s=10.0)
    caps = cell.capabilities()
    jmin, jmax = np.array(caps["joint_min"]), np.array(caps["joint_max"])
    st = cell.state()
    if st["mode"] != "ready":
        print(f"robot mode is {st['mode']!r}, not ready", file=sys.stderr)
        return 1
    box = load_box(args.box)
    if args.execute and box is None:
        sys.exit("no workspace box: run scripts/measure_workspace.py first (or --box). Refusing to move the arm.")
    q = np.array(st["position"], dtype=float)
    offset = kin.tool_offset(q, st["tcp_pose"])
    if box is not None:
        p0 = kin.tcp(q, offset)[:3, 3]
        if np.any(p0 < box[0] - 1e-3) or np.any(p0 > box[1] + 1e-3):
            sys.exit(f"the tool at {np.round(p0, 3).tolist()} is outside the workspace box: move it inside first")

    dt = 1.0 / args.hz
    mode = "EXECUTE" if args.execute else "DRY RUN (nothing is sent to the arm)"
    print(f"{mode}; task: {args.task!r}; {args.hz:g} Hz, execute {args.execution_horizon} of each chunk")
    if args.execute and input("Someone at the emergency stop? Press Enter to start the servo, anything else + Enter quits: ").strip():
        return 0

    log = open(args.log, "a")
    servo_on, step, grip_cmd = False, 0, 0.0
    try:
        if args.execute:
            cell.servo_start()
            servo_on = True
        while step < args.max_steps:
            t0 = time.monotonic()
            st = cell.state()
            if st["mode"] != "ready":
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
            K = args.execution_horizon
            times, pts = to_servo(q, arm[:K], dt, jmin, jmax, box, offset)
            log.write(json.dumps({"t": time.time(), "q": q.tolist(), "grip": grip,
                                  "arm_first": arm[0].tolist(), "arm_last": arm[K - 1].tolist(),
                                  "grip_first": float(gr[0]), "lat_s": time.monotonic() - t0}) + "\n")
            log.flush()
            if args.execute:
                cell.servo(times, pts)
                if not args.no_gripper:
                    want = float(gr[min(K - 1, len(gr) - 1)])
                    if want > 0.6 and grip_cmd < 0.5:
                        cell.gripper_close()
                        grip_cmd = 1.0
                    elif want < 0.3 and grip_cmd > 0.5:
                        cell.gripper_open()
                        grip_cmd = 0.0
                time.sleep(max(0.0, K * dt - (time.monotonic() - t0)))
                st = cell.state()
                if np.max(np.abs(np.array(st["position"]) - np.array(pts[-1]))) > MAX_FOLLOW_ERR * 2:
                    print("the arm does not follow the commands: stopping")
                    break
            else:
                print(f"step {step:3d} lat {time.monotonic() - t0:5.2f}s  q {np.round(q, 2).tolist()}  "
                      f"-> first {np.round(arm[0], 2).tolist()}  grip {float(gr[0]):.2f}")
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
        log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
