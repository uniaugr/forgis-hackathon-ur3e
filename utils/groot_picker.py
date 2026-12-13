"""Single grasp adapted from joseph/pipeline-shell (ea57fe9).

GrootPicker and the servo limits come from kitting_pipeline.py and
groot_policy_client.py. Keep the cell SDK's observation-relative deadlines.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
from cell_api import NoAnswer, Unreachable

from utils.motion_primitives import GRASP_HOME_POSE, at_grasp_home
from utils import ur_kinematics as kin

STEP = 1 / 15
STEPS = 16
MIN_AHEAD = 0.02
ACTION_WINDOW = STEPS * STEP - MIN_AHEAD
MAX_SPEED = 0.35
MAX_LEAD = math.radians(15)
MAX_FIRST_STEP = math.radians(10)
MAX_FOLLOW_ERROR = 0.09
MIN_TOOL_Z = 0.012
LIFT_MARGIN = 0.03
BOX_FILE = Path(__file__).resolve().parents[1] / "config" / "workspace_box.json"


@dataclass(frozen=True)
class Workspace:
    low: np.ndarray
    high: np.ndarray

    @classmethod
    def load(cls, bounds):
        if bounds is None:
            if not BOX_FILE.is_file():
                raise ValueError("Missing config/workspace_box.json. Use scripts/measure_workspace.py "
                                 "or supply measured bounds with --box X0 Y0 Z0 X1 Y1 Z1.")
            data = json.loads(BOX_FILE.read_text())
            if len(data["min"]) != 3 or len(data["max"]) != 3:
                raise ValueError("Expected min and max with three workspace coordinates each")
            bounds = [*data["min"], *data["max"]]
        values = np.asarray(bounds, dtype=float)
        if values.shape != (6,) or not np.isfinite(values).all() or np.any(values[:3] >= values[3:]):
            raise ValueError("Invalid workspace bounds")
        return cls(values[:3], values[3:])

    def check(self, xyz):
        p = np.asarray(xyz, dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("Invalid TCP position")
        if p[2] < MIN_TOOL_Z or np.any(p < self.low) or np.any(p > self.high):
            raise RuntimeError(f"TCP {p.round(4).tolist()} outside workspace or below minimum height")

    def check_home_path(self, state):
        # A straight TCP segment between two points in the box stays inside it.
        self.check(state["tcp_pose"][:3])
        self.check(GRASP_HOME_POSE[:3])


def joints(state, *, preview=False):
    q = np.asarray(state["position"], dtype=float)
    if not preview and state.get("mode") not in ("ready", "servo"):
        raise ValueError(f"Arm mode {state.get('mode')!r} prevents live inference")
    if not preview and not 0 <= state.get("age_s", 0) < 0.25:
        raise ValueError("Robot state is stale")
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("Cell returned invalid joint positions")
    return q


@dataclass
class Batch:
    times: list[float]
    points: list[list[float]]
    close: bool
    dropped: int

    def with_hold(self):
        tail = min(2.9, self.times[-1] + 2.0)
        return [*self.times, tail], [*self.points, self.points[-1]]


def timed_batch(at, q, arm, grip, low, high, *, horizon, threshold, closed, first):
    """Send up to horizon timely points, ending at the first close request."""
    ahead = STEP * np.arange(1, len(arm) + 1) - (time.monotonic() - at)
    indices = np.flatnonzero(ahead > MIN_AHEAD)[:horizon]
    if not len(indices):
        raise RuntimeError("Entire 15 Hz action chunk expired before dispatch")
    if not np.all((low <= q) & (q <= high)):
        raise RuntimeError("Arm outside the episode joint limits")
    if first and np.max(np.abs(arm[[0, indices[0]]] - q)) > MAX_FIRST_STEP:
        raise RuntimeError("First live policy action exceeds 10 degrees from the arm")
    close = False
    if not closed:
        requested = np.flatnonzero(grip[indices] >= threshold)
        if requested.size:
            indices = indices[:requested[0] + 1]
            close = True
    positions = []
    prev, prev_t = q, 0.
    for t, target in zip(ahead[indices], arm[indices]):
        limit = MAX_SPEED * (t - prev_t)
        bounded = np.clip(target, low, high)
        prev = prev + np.clip(bounded - prev, -limit, limit)
        prev = np.clip(prev, q - MAX_LEAD, q + MAX_LEAD)
        positions.append(prev.tolist())
        prev_t = t
    return Batch(ahead[indices].tolist(), positions, close, int(indices[0]))


class GrootPicker:
    """Run one pick. The episode shell owns homing, labels and recording."""

    def __init__(self, cell, caps, workspace, pool, predict, stop_requested, *,
                 delta, horizon=8, threshold=0.30):
        self.cell, self.workspace, self.pool = cell, workspace, pool
        self.predict, self.stop_requested = predict, stop_requested
        self.horizon, self.threshold = horizon, threshold
        state = cell.state()
        if (state.get("mode") != "ready" or state.get("moving") is not False
                or not at_grasp_home(state.get("tcp_pose") or ())):
            raise ValueError("Expected a stationary arm at Grasp Home after recording started")
        self.start = joints(state)
        workspace.check_home_path(state)
        self.offset = kin.tool_offset(self.start, state["tcp_pose"])
        low, high = (np.asarray(caps[k], float) for k in ("joint_min", "joint_max"))
        if low.shape != (6,) or high.shape != (6,):
            raise ValueError("Invalid cell joint limits")
        self.low = np.maximum(self.start - delta, low + 0.02)
        self.high = np.minimum(self.start + delta, high - 0.02)
        if not np.all((self.low <= self.start) & (self.start <= self.high)):
            raise ValueError("Invalid cell joint limits or starting pose")

    def _check_motion(self, target):
        state = self.cell.state()
        q = joints(state)
        if np.max(np.abs(q - target)) > MAX_FOLLOW_ERROR:
            raise RuntimeError("Arm did not follow the policy trajectory")
        self.workspace.check(state["tcp_pose"][:3])
        return state["tcp_pose"][2]

    def _holding(self):
        grip = self.cell.gripper_state()
        if grip.get("busy") or not isinstance(grip.get("grip_detected"), bool):
            raise RuntimeError("Cannot confirm gripper state")
        return grip["grip_detected"]

    def _close(self, target, until):
        # Keep the servo stationary while the blocking close runs off-thread.
        self.cell.servo([2.9], [target])
        if time.monotonic() >= until or self.stop_requested(0):
            return False
        deadline = min(until, time.monotonic() + 2.9)
        future = self.pool.submit(self.cell.gripper_close)
        try:
            while not future.done():
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self.stop_requested(min(0.02, remaining)):
                    raise RuntimeError("Gripper closure interrupted. Check the grasp before moving.")
            future.result()
            return True
        except BaseException:
            if not future.cancel():
                self.cell.gripper_stop()
            raise

    def _forecast(self, until):
        deadline = time.monotonic() + ACTION_WINDOW
        future = self.pool.submit(self.predict)
        while True:
            now = time.monotonic()
            if now >= until:
                return None
            if now >= deadline:
                raise TimeoutError("Prediction missed the action window. Stopping the servo.")
            wait = 0 if future.done() else min(0.02, until - now, deadline - now)
            if self.stop_requested(wait):
                return None
            if future.done():
                return future.result()

    def pick(self, seconds):
        if self._holding():
            raise RuntimeError("Expected an empty gripper at Grasp Home")
        try:
            self.cell.servo_start()
        except Unreachable:
            raise
        except (NoAnswer, KeyboardInterrupt):
            self.cell.servo_stop()
            raise
        try:
            self.cell.servo([2.0], [self.start.tolist()])
            return self._run(time.monotonic() + seconds)
        finally:
            self.cell.servo_stop()

    def _run(self, until):
        closed_at = None
        turns = dropped = 0
        while time.monotonic() < until:
            prediction = self._forecast(until)
            if prediction is None:
                break
            at, q, arm, grip = prediction
            self.workspace.check(kin.tcp(q, self.offset)[:3, 3])
            batch = timed_batch(at, q, arm, grip, self.low, self.high, horizon=self.horizon,
                                threshold=self.threshold, closed=closed_at is not None, first=turns == 0)
            for point in batch.points:
                self.workspace.check(kin.tcp(point, self.offset)[:3, 3])
            if time.monotonic() >= until or self.stop_requested(0):
                break
            if time.monotonic() - at >= ACTION_WINDOW:
                raise TimeoutError("Action window expired during path validation")
            self.cell.servo(*batch.with_hold())
            if time.monotonic() - at >= ACTION_WINDOW:
                raise TimeoutError("Servo reply arrived after the action window")
            turns += 1
            dropped += batch.dropped
            remaining = until - time.monotonic()
            if remaining <= 0 or self.stop_requested(min(batch.times[-1], remaining)):
                break
            if time.monotonic() >= until:
                break
            endpoint = batch.points[-1]
            z = self._check_motion(endpoint)
            if batch.close:
                if time.monotonic() >= until or self.stop_requested(0):
                    break
                if not self._close(endpoint, until):
                    break
                closed_at = self._check_motion(endpoint)
            if closed_at is not None:
                if not self._holding():
                    return "No part detected in the gripper"
                if z >= closed_at + LIFT_MARGIN and not batch.close:
                    return "Grip confirmed after at least 3 cm of lift"
            print(f"Batch {turns}: {len(batch.points)} steps, {dropped} late targets dropped so far, "
                  f"TCP z {z:.3f} m", flush=True)
        # Stop immediately on cancellation. Do not delay servo_stop for a sensor read.
        if closed_at is not None:
            raise RuntimeError("Holding a part without a verified lift. No automatic return home.")
        return "Pick ended without a confirmed grasp"
