"""A virtual UR3 cell with the same call surface as `cell_api.Cell`, for tests and dry runs. Never touches a robot.

`FakeCell`      pure simulation: joints follow every command instantly, a grasp succeeds when the tool is down inside
                the source crate (or as scripted), every gripper release is logged with its position so a test can say
                which bin a block landed in.
`FakeCell(real=cell)`  a DRY RUN against the live cell: it starts from the real arm's joints, serves the real camera
                images, and swallows every command that would move something. Reads are the only thing sent out.

Frames and units follow cell_api: rad, m, base frame, pose = [x, y, z, qx, qy, qz, qw].
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np

import ur_ik as ik
import ur_kinematics as kin

try:  # the real exception type when cell_api is installed, so code under test catches the same thing
    from cell_api import CellError
except ImportError:  # pragma: no cover - tests without cell_api

    class CellError(RuntimeError):
        pass


JOINT_NAMES = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
OPEN_M, CLOSED_M = 0.0946, 0.0007
MAX_SERVO_LEAD_RAD = 0.1  # the real cell refuses a servo point farther than this from the arm


class FakeCell:
    def __init__(
        self,
        q0: Sequence[float],
        tool_length_m: float = 0.1773,
        real=None,
        block_width_m: float = 0.012,
        grasp_results: Iterable[bool] | None = None,
        crate_xy: Sequence[float] | None = None,
        crate_half_xy: Sequence[float] = (0.118, 0.168),
        grasp_z_max: float = 0.10,
    ) -> None:
        self.q = np.array(q0, dtype=float)
        self.real = real
        self._caps = real.capabilities() if real is not None and hasattr(real, "capabilities") else None
        if real is not None and hasattr(real, "state"):
            st0 = real.state()
            self.offset = kin.tool_offset(np.array(st0["position"], dtype=float), st0["tcp_pose"])
        else:
            self.offset = ik.tool_z_offset(tool_length_m)
        self._jmin = np.array(self._caps["joint_min"], dtype=float) if self._caps else np.full(6, -2 * math.pi)
        self._jmax = np.array(self._caps["joint_max"], dtype=float) if self._caps else np.full(6, 2 * math.pi)
        self.block_width_m = block_width_m
        self._scripted = iter(grasp_results) if grasp_results is not None else None
        self.crate_xy = None if crate_xy is None else np.asarray(crate_xy, dtype=float)
        self.crate_half_xy = np.asarray(crate_half_xy, dtype=float)
        self.grasp_z_max = grasp_z_max
        self.width = OPEN_M
        self.holding = False
        self.mode = "ready"
        self.servo_on = False
        self.log: list[tuple] = []  # (command, detail) of everything that would have moved something
        self.releases: list[dict] = []  # each gripper_open that let go of a block: {"xyz": [...]}
        self.max_servo_jump = 0.0

    # ------------------------------------------------------------------ reads
    def capabilities(self) -> dict:
        if self._caps is not None:
            return dict(self._caps)
        return {
            "joint_names": JOINT_NAMES,
            "joint_min": [-2 * math.pi] * 6,
            "joint_max": [2 * math.pi] * 6,
            "joint_velocity_max": [0.5] * 6,
        }

    def state(self) -> dict:
        T = kin.tcp(self.q, self.offset)
        return {
            "position": self.q.tolist(),
            "tcp_pose": ik.T_to_pose(T),
            "mode": self.mode,
            "moving": False,
            "age_s": 0.0,
        }

    def image(self, camera: str) -> bytes:
        return self.real.image(camera) if self.real is not None else b"fake-jpeg-" + camera.encode()

    def image_array(self, camera: str):
        if self.real is not None:
            return self.real.image_array(camera)
        return np.zeros((480, 640, 3), dtype=np.uint8)

    def gripper_state(self) -> dict:
        return {"width": self.width, "busy": False, "grip_detected": self.holding}

    # ------------------------------------------------------------------ moves
    def _check_joints(self, q) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        if q.shape != (6,) or not np.all(np.isfinite(q)) or np.any(q < self._jmin) or np.any(q > self._jmax):
            raise CellError(f"refused: joints out of range {q}")
        return q

    def move_j(self, joints, speed: float = 0.0, acceleration: float = 0.0) -> str:
        self.q = self._check_joints(joints)
        self.log.append(("move_j", self.q.tolist()))
        return "done"

    def move_l(self, pose, speed: float = 0.0, acceleration: float = 0.0) -> str:
        T = kin.pose_to_T(pose)
        try:
            self.q = ik.solve(T, self.offset, self.q, self._jmin, self._jmax)
        except ik.IKError as exc:
            raise CellError(f"refused: {exc}") from exc
        self.log.append(("move_l", list(pose)))
        return "done"

    def stop(self) -> str:
        self.log.append(("stop", None))
        return "stopped"

    def servo_start(self) -> str:
        if self.servo_on:
            raise CellError("servo already running")
        self.servo_on = True
        self.log.append(("servo_start", None))
        return "started"

    def servo(self, times, positions) -> str:
        if not self.servo_on:
            raise CellError("servo is not running")
        if any(b <= a for a, b in zip(times[:-1], times[1:])) or times[-1] > 3.0:
            raise CellError("refused: bad servo times")
        first = self._check_joints(positions[0])
        jump = float(np.max(np.abs(first - self.q)))
        self.max_servo_jump = max(self.max_servo_jump, jump)
        if jump > MAX_SERVO_LEAD_RAD:
            raise CellError(f"refused: servo point {jump:.2f} rad from the arm")
        self.q = self._check_joints(positions[-1])  # the arm "follows" at once
        return "ok"

    def servo_stop(self) -> str:
        self.servo_on = False
        self.log.append(("servo_stop", None))
        return "stopped"

    # ------------------------------------------------------------------ gripper
    def _block_under_tool(self) -> bool:
        p = kin.tcp(self.q, self.offset)[:3, 3]
        if self.crate_xy is None:
            return True
        return bool(np.all(np.abs(p[:2] - self.crate_xy) <= self.crate_half_xy) and p[2] <= self.grasp_z_max)

    def gripper_open(self) -> str:
        if self.holding:
            self.releases.append({"xyz": kin.tcp(self.q, self.offset)[:3, 3].tolist()})
        self.holding, self.width = False, OPEN_M
        self.log.append(("gripper_open", None))
        return "open"

    def gripper_close(self) -> str:
        ok = next(self._scripted, True) if self._scripted is not None else self._block_under_tool()
        self.holding = bool(ok)
        self.width = self.block_width_m if ok else CLOSED_M
        self.log.append(("gripper_close", self.holding))
        return "closed"

    # ------------------------------------------------------------------ not simulated
    def enable(self, on: bool = True) -> str:
        return "ok"

    def recover(self) -> str:
        self.mode = "ready"
        return "ok"
