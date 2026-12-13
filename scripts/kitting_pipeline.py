#!/usr/bin/env python3
"""Outer shell of the kitting pipeline: a colour recipe -> repeated (observe, pick, check, place) until the kit is right.

    "3 blue, 1 black, 1 beige"
      loop until the kit is complete / the clock runs out / stop / too many misses:
        OBSERVE   arm out of the head camera's view: detect the centres of the grey (source), kit and reject boxes and
                  count the pieces of each colour in the grey box
        CHOOSE    1. the colour still requested the most (and seen in the box)   2. else the needed colour seen the most
                  3. else: nothing usable is visible -> NEEDS_RESET (reset logic is a hook, not written yet)
        HOVER     IK to the grey box centre, 17 cm above its floor (tool z 0.182 m)
        PICK      ask the VLA (GR00T) to grasp that colour, then ALWAYS return to the hover pose
                  failed -> open gripper, retry (re-observe, colour re-chosen; a colour that fails twice is deprioritised)
        CHECK     held piece goes to the fixed check position (always IK, base-frame TCP); two-view atlas: colour + defect -> kit | reject | back
        PLACE     to the centre of the destination box, drop, then return to the hover pose above the grey box

Pieces (each one a plain class you can swap or test alone):
  Stations      nominal geometry (sim twin until taught: config/stations.json); the live box centres come from the camera
  Arm           the one place that moves the robot. The cell's move_l / move_j do the motion; ur_ik only VERIFIES each path
                (workspace box, table height, joint limits, no branch flip) BEFORE the command is sent.
  Scene source  scene_perception.CameraScene (head camera) or BookkeepingScene (no vision: sim, tests, dry runs)
  PickPolicy    GrootPicker (closed loop, the learned policy) or ScriptedPicker (open loop, for tests and fallback)
  Inspector     AtlasInspector (default), HttpInspector (optional service), or NullInspector (simulation)
  KittingRun    the state machine, with an event log (runs/<ts>/events.jsonl) and a status.json the UI can poll.

Run:
  python scripts/kitting_pipeline.py --sim --instruction "3 blue, 1 black, 1 beige"       # pure simulation, no network
  python scripts/kitting_pipeline.py --instruction "..." --picker groot --inspector atlas    # DRY RUN on the live cell:
                                                    reads state/cameras, calls the policy, moves NOTHING
  python scripts/kitting_pipeline.py ... --execute                                        # moves the arm (see below)

SAFETY (CLAUDE.md applies): --execute needs config/workspace_box.json (or --box), taught stations, the camera calibration
(config/overhead_homography.json), a configured check position (inspect_xyz), and "someone at the emergency stop" confirmed at the prompt;
Ctrl-C calls cell.stop(); a box detected far from where it should be, an IK or a safety failure aborts the run instead
of improvising. Teleop or touching a part during a run disqualifies that run: no human input once started.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ur_ik as ik  # noqa: E402
from scene_perception import HOMOGRAPHY_FILE, BookkeepingScene  # noqa: E402
import ur_kinematics as kin  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
COLORS = ("blue", "black", "beige")
STOCK = {"blue": 10, "black": 8, "beige": 2}  # what the judges put in the source bin
YAW_POLICY_START = math.atan2(-0.948, -0.314)  # tool heading of the sim demos' start pose (config/sim_layout.json)


class SafetyError(RuntimeError):
    """A planned path would leave the allowed volume or break a limit. Nothing was sent to the arm."""


# ============================================================================= instruction
_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "a": 1, "an": 1}


def parse_instruction(text: str) -> dict[str, int]:
    """'2 blue, 2 black, 1 beige' / 'two blue and a beige' -> {'blue': 2, 'beige': 1}. Raises ValueError if unclear."""
    need: Counter = Counter()
    parts = re.split(r"\s*(?:,\s*(?:and\s+)?|\band\b|\+)\s*|\s+(?=\d+\s)", text.lower().strip())
    for part in parts:
        match = re.fullmatch(r"(\d+|one|two|three|four|five|an?)\s+(blue|black|beige)(?: blocks?)?", part)
        if not match or (match[1].isdigit() and int(match[1]) == 0):
            raise ValueError(f"expected a positive count and colour, got {part!r}")
        num, color = match.groups()
        need[color] += int(num) if num.isdigit() else _WORDS[num]
    for color, n in need.items():
        if n > STOCK[color]:
            raise ValueError(f"asked for {n} {color} but the source bin only has {STOCK[color]}")
    return dict(need)


# ============================================================================= stations
@dataclass
class Stations:
    """Geometry the motion needs, all in the robot base frame (m). Positions come from the sim twin until taught."""

    source_xy: tuple[float, float] = (0.36, -0.245)
    kit_xy: tuple[float, float] = (0.155, -0.34)
    reject_xy: tuple[float, float] = (0.162, -0.145)
    source_top_z: float = 0.127  # rim height of each container (floor + inner height)
    kit_top_z: float = 0.077
    reject_top_z: float = 0.070
    start_z: float = 0.19  # tool height of the policy's start pose above the crate centre
    travel_z: float = 0.19  # transit height with a block held: clears the crate rim (0.127) and is the most the UR3 reaches above the crate
    release_clearance_m: float = 0.03  # tool z above a container's rim when the block is let go
    yaw: float = YAW_POLICY_START  # tool heading kept for the whole run (what the policy was trained on)
    min_tool_z: float = 0.012  # the tool tip never below this (table / crate floor)
    source_floor_z: float = 0.012  # top of the grey box floor
    hover_height_m: float = 0.17  # hover over the grey box centre: tool z = floor + 0.17 m (= 0.182; the sim demos start at 0.19 +-0.01)
    inspect_xyz: tuple[float, float, float] | None = None  # CHECK position (tool tip, base frame): reached by IK
    inspect_yaw: float | None = None  # tool heading at the check position; default: the run's `yaw`
    inspect_quat: tuple[float, float, float, float] | None = None  # optional full orientation [qx qy qz qw] if the camera needs a tilt
    observe_joints: tuple[float, ...] | None = None  # taught pose with the arm out of the head camera's view; default: home
    home_joints: tuple[float, ...] | None = None  # default: MotionPrimitives' taught home
    calibrated: bool = False  # True once config/stations.json has measured values

    @property
    def hover_z(self) -> float:
        return self.source_floor_z + self.hover_height_m

    @property
    def transfer_min_z(self) -> float:
        return max(self.source_top_z, self.kit_top_z, self.reject_top_z) + self.release_clearance_m

    def inspect_T(self) -> np.ndarray | None:
        """The fixed check pose as a 4x4, or None if unconfigured."""
        if self.inspect_xyz is None:
            return None
        if self.inspect_quat is not None:
            return kin.pose_to_T([*self.inspect_xyz, *self.inspect_quat])
        return ik.tool_down_T(self.inspect_xyz, self.yaw if self.inspect_yaw is None else self.inspect_yaw)

    @classmethod
    def load(cls, layout: Path = REPO / "config" / "sim_layout.json", taught: Path = REPO / "config" / "stations.json") -> "Stations":
        st = cls()
        try:
            lay = json.loads(Path(layout).read_text())
            top = lambda b: float(b["floor_thickness"] + b["inner_size"][2])  # noqa: E731
            st = cls(
                source_xy=tuple(lay["source_crate"]["center"][:2]),
                kit_xy=tuple(lay["kit_bin"]["center"][:2]),
                reject_xy=tuple(lay["reject_bin"]["center"][:2]),
                source_top_z=top(lay["source_crate"]),
                kit_top_z=top(lay["kit_bin"]),
                reject_top_z=top(lay["reject_bin"]),
                start_z=float(lay["start"]["z_m"]),
                source_floor_z=float(lay["source_crate"]["floor_thickness"]),
            )
        except (OSError, KeyError, ValueError):
            pass
        if Path(taught).exists():
            data = json.loads(Path(taught).read_text())
            data.pop("_note", None)
            for key in ("source_xy", "kit_xy", "reject_xy", "inspect_xyz", "inspect_quat", "observe_joints", "home_joints"):
                if data.get(key) is not None:
                    data[key] = tuple(data[key])
            for key, value in data.items():
                if key not in cls.__dataclass_fields__ or key == "calibrated":
                    raise ValueError(f"{taught}: unknown key {key!r}")
                setattr(st, key, value)
            required = {"source_xy", "kit_xy", "reject_xy", "source_floor_z", "source_top_z", "kit_top_z", "reject_top_z"}
            st.calibrated = required <= data.keys()
            for key, value in data.items():
                if value is None and key in {"inspect_xyz", "inspect_yaw", "inspect_quat", "observe_joints", "home_joints"}:
                    continue
                size = {"inspect_xyz": 3, "inspect_quat": 4, "observe_joints": 6, "home_joints": 6}.get(key)
                if key.endswith("_xy"):
                    size = 2
                arr = np.asarray(value)
                if arr.shape != (() if size is None else (size,)) or arr.dtype.kind not in "iuf" or not np.isfinite(arr).all():
                    raise ValueError(f"{taught}: invalid {key}")
            if st.inspect_quat is not None and not np.isclose(np.linalg.norm(st.inspect_quat), 1, atol=0.001):
                raise ValueError("inspect_quat must be a unit quaternion")
            if not (0 <= st.source_floor_z < st.source_top_z < st.hover_z <= st.travel_z
                    and min(st.kit_top_z, st.reject_top_z, st.release_clearance_m) > 0
                    and max(st.source_top_z, st.kit_top_z, st.reject_top_z) + st.release_clearance_m <= st.travel_z):
                raise ValueError("inconsistent floor, rim, hover, release or travel heights")
        return st


# ============================================================================= arm
@dataclass
class SafetyLimits:
    box_min: np.ndarray | None = None  # workspace box (config/workspace_box.json), tool tip, base frame
    box_max: np.ndarray | None = None
    min_tool_z: float = 0.001
    joint_move_speed: float = 0.5  # rad/s for move_j transfers
    line_speed: float = 0.10  # m/s for move_l paths


class Arm:
    """Check sampled paths before dispatching moves to the cell."""

    def __init__(self, cell, stations: Stations, limits: SafetyLimits, prim=None, now=time.monotonic, sleep=time.sleep) -> None:
        self.cell, self.st, self.lim, self.prim = cell, stations, limits, prim
        self.now, self.sleep = now, sleep
        self.guard: Callable[[], None] = lambda: None
        caps = cell.capabilities()
        self.jmin, self.jmax = np.array(caps["joint_min"], float), np.array(caps["joint_max"], float)
        s = cell.state()
        self.offset = kin.tool_offset(np.array(s["position"], float), s["tcp_pose"])  # whatever tool.yaml says on the cell
        self.lim.min_tool_z = max(self.lim.min_tool_z, stations.min_tool_z)

    # -- state
    def q(self) -> np.ndarray:
        return np.array(self.cell.state()["position"], dtype=float)

    def tcp_T(self) -> np.ndarray:
        return kin.tcp(self.q(), self.offset)

    def tcp_xyz(self) -> np.ndarray:
        return self.tcp_T()[:3, 3]

    def ready(self) -> None:
        s = self.cell.state()
        if s["mode"] != "ready" or s.get("moving"):
            raise SafetyError(f"robot is {s['mode']!r}{' and moving' if s.get('moving') else ''}, not ready")

    # -- checks
    def check_points(self, pts: np.ndarray, what: str) -> None:
        if not np.isfinite(pts).all():
            raise SafetyError(f"{what}: non-finite tool position")
        for p in pts:
            if p[2] < self.lim.min_tool_z - 1e-4:
                raise SafetyError(f"{what}: tool z {p[2]:.3f} m is below the minimum {self.lim.min_tool_z:.3f} m")
            if self.lim.box_min is not None and (np.any(p < self.lim.box_min - 1e-3) or np.any(p > self.lim.box_max + 1e-3)):
                raise SafetyError(f"{what}: tool at {np.round(p, 3).tolist()} leaves the workspace box")

    def check_path(self, path, what: str) -> np.ndarray:
        arr = np.asarray(path)
        if arr.ndim != 2 or arr.shape[1] != 6 or not np.isfinite(arr).all():
            raise SafetyError(f"{what}: invalid joint path")
        if np.any(arr < self.jmin + 0.01) or np.any(arr > self.jmax - 0.01):
            raise SafetyError(f"{what}: a joint leaves its limits")
        points = ik.sample_path_cartesian(path, self.offset)
        self.check_points(points, what)
        return points

    # -- Cartesian line: IK verifies the whole straight path first, then the cell's own move_l runs it
    def line_to(self, xyz, yaw: float | None = None, what: str = "line", speed: float | None = None) -> None:
        yaw = self.st.yaw if yaw is None else yaw
        goal = ik.tool_down_T(xyz, yaw)
        path = ik.plan_line(self.q(), goal, self.offset, self.jmin, self.jmax)  # raises IKError: unreachable / branch flip
        self.check_path(path, what)  # raises SafetyError: box, table, joint limits
        self.guard()
        self.cell.move_l(ik.T_to_pose(goal), speed=speed or self.lim.line_speed)

    def preflight(self, source_xy=None, kit_xy=None, reject_xy=None) -> list[str]:
        """Every pose the run will visit, checked for reachability (tool down, fixed heading) from the current arm
        pose, for the given (e.g. camera-detected) box centres. Returns the problems found (empty = fine)."""
        st, q0, problems = self.st, self.q(), []
        boxes = (("source", st.source_xy if source_xy is None else source_xy, st.source_top_z), ("kit", st.kit_xy if kit_xy is None else kit_xy, st.kit_top_z),
                 ("reject", st.reject_xy if reject_xy is None else reject_xy, st.reject_top_z))
        for name, xy, top in boxes:
            zs = [("travel", st.travel_z), ("release", top + st.release_clearance_m)]
            if name == "source":
                zs.append(("hover", st.hover_z))
            for what, z in zs:
                p = np.array([*xy, z])
                try:
                    q = ik.solve(ik.tool_down_T(p, st.yaw), self.offset, q0, self.jmin, self.jmax)
                    self.check_points(ik.sample_path_cartesian([q], self.offset), f"{name} {what}")
                except (ik.IKError, SafetyError) as exc:
                    problems.append(f"{name} {what} z={z:.3f}: {exc}")
        if st.hover_z < st.transfer_min_z or st.travel_z < st.transfer_min_z:
            problems.append("hover or travel below rim clearance")
        T = st.inspect_T()
        if T is not None:
            try:
                if T[2, 3] < st.transfer_min_z:
                    raise SafetyError("below rim clearance")
                q = ik.solve(T, self.offset, q0, self.jmin, self.jmax)
                self.check_points(ik.sample_path_cartesian([q], self.offset), "check position")
            except (ik.IKError, SafetyError) as exc:
                problems.append(f"check position {np.round(T[:3, 3], 3).tolist()}: {exc}")
        q_obs = None if st.observe_joints is None else np.array(st.observe_joints, dtype=float)
        if q_obs is None:
            q_obs = self.home_joints()
        if q_obs is not None:
            try:
                self.check_path([q_obs], "observe pose")
            except SafetyError as exc:
                problems.append(f"observe pose: {exc}")
        return problems

    def is_tool_down(self, tol_deg: float = 8.0) -> bool:
        return float(-self.tcp_T()[2, 2]) >= math.cos(math.radians(tol_deg))

    def go(self, xyz, what: str = "go", yaw: float | None = None) -> None:
        """Safe transit to a tool-down pose: straight up to travel height, a verified joint-space transfer, straight down.
        A short vertical move is just a line."""
        st, goal, p = self.st, np.asarray(xyz, float), self.tcp_xyz()
        target_yaw = st.yaw if yaw is None else yaw
        yaw_diff = abs(float(ik.wrap_pi(ik.tool_yaw(self.tcp_T()) - target_yaw)))
        if self.is_tool_down() and float(np.linalg.norm(p[:2] - goal[:2])) < 0.02 and yaw_diff < 0.1:
            self.line_to(goal, yaw=target_yaw, what=what)
            return
        transit_z = max(st.travel_z, float(goal[2]))
        if self.is_tool_down() and p[2] < transit_z - 0.01:
            self.line_to((*p[:2], transit_z), yaw=ik.tool_yaw(self.tcp_T()), what=f"{what}: rise")
        self.joint_to_pose((*goal[:2], transit_z), yaw=target_yaw, what=f"{what}: transfer")
        if goal[2] < transit_z - 0.005:
            self.line_to(goal, yaw=target_yaw, what=f"{what}: descend")

    def go_T(self, T: np.ndarray, what: str) -> None:
        """Always by IK: solve the pose (nearest branch to where the arm is), then the same safe transit as `go`:
        straight up to travel height if the tool is down and low, then a verified joint-space transfer."""
        T = np.asarray(T, float)
        if self.is_tool_down() and self.tcp_xyz()[2] < self.st.travel_z - 0.01:
            self.line_to((*self.tcp_xyz()[:2], self.st.travel_z), what=f"{what}: rise")
        q = ik.solve(T, self.offset, self.q(), self.jmin, self.jmax)  # IKError if unreachable
        self.check_points(ik.sample_path_cartesian([q], self.offset), what)
        self.joint_to(q, what)

    def go_joints(self, q, what: str) -> None:
        """Same, to a taught joint pose (observe / inspect): rise first if the tool is down and low."""
        if self.is_tool_down() and self.tcp_xyz()[2] < self.st.travel_z - 0.01:
            self.line_to((*self.tcp_xyz()[:2], self.st.travel_z), what=f"{what}: rise")
        self.joint_to(np.asarray(q, float), what)

    # -- joint-space transfer between two verified poses (for big repositioning, away from the objects)
    def joint_to_pose(self, xyz, yaw: float | None = None, what: str = "transfer") -> None:
        yaw = self.st.yaw if yaw is None else yaw
        q0 = self.q()
        q1 = ik.solve(ik.tool_down_T(xyz, yaw), self.offset, q0, self.jmin, self.jmax)
        self.joint_to(q1, what)

    def joint_to(self, q1, what: str = "transfer") -> None:
        q0, q1 = self.q(), np.asarray(q1, float)
        n = max(2, math.ceil(float(np.max(np.abs(q1 - q0))) / 0.05))
        path = [q0 + (q1 - q0) * i / n for i in range(n + 1)]
        points = self.check_path(path, what)
        if np.min(points[:, 2]) < self.st.transfer_min_z - 1e-4:
            raise SafetyError(f"{what}: joint transfer below rim clearance")
        self.guard()
        self.cell.move_j(q1.tolist(), speed=self.lim.joint_move_speed)

    def home_joints(self) -> np.ndarray | None:
        if self.st.home_joints is not None:
            return np.array(self.st.home_joints)
        if self.prim is not None:
            return np.array(self.prim._poses["home"])
        return None

    def home(self) -> None:
        q1 = self.home_joints()
        if q1 is None:
            raise SafetyError("no home pose: pass MotionPrimitives or Stations.home_joints")
        self.joint_to(q1, "home")

    # -- gripper
    @staticmethod
    def _gripper_holding(state: dict) -> bool:
        if state.get("grip_detected"):
            return True
        # Damiao gripper can clear grip_detected while stationary even when firmly holding a terminal block (25-75 mm).
        w = state.get("width")
        return w is not None and math.isfinite(w) and 0.020 <= float(w) <= 0.080

    def require_grip(self, held: bool) -> None:
        for attempt in range(1 if held else 4):
            state = self.cell.gripper_state()
            is_held = self._gripper_holding(state) if held else bool(state.get("grip_detected"))
            if not state.get("busy") and is_held is held:
                return
            if not held and attempt < 3:
                self.sleep(0.1)
        raise SafetyError("grasp lost or unconfirmed" if held else "empty gripper not confirmed")

    def gripper_open(self) -> None:
        self.guard()
        self.cell.gripper_open()

    def gripper_close(self) -> dict:
        self.guard()
        self.cell.gripper_close()
        return self.cell.gripper_state()


# ============================================================================= pick / inspect interfaces
@dataclass
class PickResult:
    ok: bool
    reason: str = ""
    steps: int = 0


@dataclass
class Verdict:
    color: str  # "blue" | "black" | "beige" | "unknown"
    is_defective: bool
    confidence: float
    decision: str  # "kit" | "reject" | "return_to_source"
    reason: str = ""
    unavailable: bool = False


class PickPolicy(Protocol):
    def pick(self, color: str) -> PickResult: ...


class Inspector(Protocol):
    def inspect(self, expected_color: str, needed: list[str]) -> Verdict: ...


class ScriptedPicker:
    """Open-loop pick at the crate centre: down, close, up. For tests, dry runs and as a debugging fallback."""

    def __init__(self, arm: Arm, grasp_z: float = 0.03, lift_z: float | None = None) -> None:
        self.arm, self.grasp_z, self.lift_z = arm, grasp_z, lift_z

    def pick(self, color: str) -> PickResult:
        st, xy = self.arm.st, self.arm.tcp_xyz()[:2]  # straight down from wherever the hover pose is
        self.arm.gripper_open()
        self.arm.require_grip(False)
        self.arm.line_to((*xy, self.grasp_z), what="pick: descend")
        g = self.arm.gripper_close()
        self.arm.line_to((*xy, self.lift_z or st.start_z), what="pick: lift")
        return PickResult(bool(g.get("grip_detected")), "scripted pick", 0)


class VisionIKPicker:
    """Classical vision + verified UR3 IK fallback picker.

    Uses piece (x, y, yaw) detections from the latest observed Scene (populated by CameraScene.observe_image),
    selects an isolated, reachable candidate of the requested colour, aligns the gripper jaws across its narrow
    axis, descends slowly on a verified straight line, closes, and lifts.
    """

    def __init__(
        self,
        arm: Arm,
        grasp_z: float | None = None,
        descent_speed: float = 0.04,
        lift_speed: float = 0.06,
        retry_exclude_radius_m: float = 0.025,
        reject_blocked: bool = False,
        soft_contact_n: float = 28.0,
        on_event=None,
    ) -> None:
        self.arm = arm
        self.grasp_z = grasp_z
        self.descent_speed = descent_speed
        self.lift_speed = lift_speed
        self.retry_exclude_radius_m = retry_exclude_radius_m
        self.reject_blocked = reject_blocked
        self.soft_contact_n = soft_contact_n
        self.on_event = on_event
        self._scene = None
        self._failed_xy: list[tuple[str, float, float]] = []

    def set_scene(self, scene) -> None:
        self._scene = scene

    def _effective_grasp_z(self) -> float:
        z = 0.00175 if self.grasp_z is None else float(self.grasp_z)
        return max(z, self.arm.lim.min_tool_z)

    def _failed_near(self, color: str, xy: tuple[float, float]) -> bool:
        return any(
            c == color and math.hypot(xy[0] - fx, xy[1] - fy) <= self.retry_exclude_radius_m
            for c, fx, fy in self._failed_xy
        )

    @staticmethod
    def _wrench_fz(cell) -> float | None:
        w = cell.state().get("wrench")
        if w is not None and len(w) >= 3 and math.isfinite(w[2]):
            return float(w[2])
        return None

    @staticmethod
    def _fingers_clear(target, yaw: float, all_pieces, source_xy, nominal_xy=None) -> tuple[bool, bool, float]:
        """Check whether the open gripper finger tips (±50 mm along tool +Y, ±11 mm along tool +X)
        stay inside the grey crate walls and clear of neighboring pieces (any colour)."""
        ux, uy = math.sin(yaw), -math.cos(yaw)
        vx, vy = math.cos(yaw), math.sin(yaw)
        outer_span, side_pad = 0.050, 0.011
        corners = tuple(
            (target.xy[0] + s1 * outer_span * ux + s2 * side_pad * vx,
             target.xy[1] + s1 * outer_span * uy + s2 * side_pad * vy)
            for s1 in (1.0, -1.0)
            for s2 in (1.0, -1.0)
        )
        # Crate inner floor half-extents are ~0.115 m (X) x 0.165 m (Y); keep ~5-7 mm buffer inside walls.
        cx, cy = source_xy
        wall_margin = min(
            min(0.110 - abs(fx - cx), 0.158 - abs(fy - cy))
            for fx, fy in corners
        )
        wall_clear = wall_margin >= 0.0
        half_open = 0.047
        pads = (
            (target.xy[0] + half_open * ux, target.xy[1] + half_open * uy),
            (target.xy[0] - half_open * ux, target.xy[1] - half_open * uy),
        )
        neighbor_clear = True
        for other in all_pieces:
            if other is target:
                continue
            if any(math.hypot(other.xy[0] - fx, other.xy[1] - fy) < 0.032 for fx, fy in pads):
                neighbor_clear = False
                break
        return neighbor_clear, wall_clear, wall_margin

    def _select_candidate(self, color: str):
        pieces = getattr(self._scene, "pieces", ()) if self._scene is not None else ()
        matching = [p for p in pieces if p.color == color]
        if not matching:
            return None
        arm, st = self.arm, self.arm.st
        source_xy = self._scene.source_xy if self._scene is not None else st.source_xy
        q_now = arm.q()
        cur_yaw = ik.tool_yaw(arm.tcp_T()) if arm.is_tool_down() else st.yaw
        grasp_z = self._effective_grasp_z()
        # Evaluate both narrow-axis (target.yaw / +pi) and wide-axis (+-pi/2) grasps so open fingers (±62 mm outer)
        # stay conservatively inside crate walls and rotate away from neighboring blocks.
        candidates = []
        for p in matching:
            dx = abs(p.xy[0] - source_xy[0])
            dy = abs(p.xy[1] - source_xy[1])
            in_edge_zone = dx > 0.065 or dy > 0.095
            failed = self._failed_near(color, p.xy)
            dist = math.hypot(dx, dy)
            narrow_yaws = sorted(
                (float(ik.wrap_pi(p.yaw)), float(ik.wrap_pi(p.yaw + math.pi))),
                key=lambda y: abs(float(ik.wrap_pi(y - cur_yaw))),
            )
            wide_yaws = sorted(
                (float(ik.wrap_pi(p.yaw + math.pi / 2)), float(ik.wrap_pi(p.yaw - math.pi / 2))),
                key=lambda y: abs(float(ik.wrap_pi(y - cur_yaw))),
            )
            yaw_options = [(y, False) for y in narrow_yaws] + [(y, True) for y in wide_yaws] + [(st.yaw, True)]
            for yaw, is_wide in yaw_options:
                neighbor_clear, wall_clear, wall_margin = self._fingers_clear(
                    p, yaw, pieces, source_xy, nominal_xy=st.source_xy
                )
                both_clear = neighbor_clear and wall_clear
                if self.reject_blocked and not both_clear:
                    continue
                rank = (
                    not wall_clear,
                    failed,
                    not neighbor_clear,
                    in_edge_zone,
                    is_wide,
                    -round(wall_margin, 3),
                    dist,
                    p.estimated_count > 1,
                    abs(float(ik.wrap_pi(yaw - cur_yaw))),
                )
                candidates.append((rank, p, yaw))

        candidates.sort(key=lambda item: item[0])
        approach_zs = [st.hover_z]
        low_z = max(st.transfer_min_z + 0.003, 0.150)
        if low_z < st.hover_z - 0.002:
            approach_zs.append(low_z)
        in_crate_z = 0.080
        for _, target, yaw in candidates:
            # 1. Try direct high approach (above the crate rim).
            for approach_z in approach_zs:
                try:
                    q_top = ik.solve(ik.tool_down_T((*target.xy, approach_z), yaw), arm.offset, q_now, arm.jmin, arm.jmax)
                    arm.check_path([q_top], "vision pick: approach")
                    down_path = ik.plan_line(q_top, ik.tool_down_T((*target.xy, grasp_z), yaw), arm.offset, arm.jmin, arm.jmax)
                    arm.check_path(down_path, "vision pick: descend")
                    return target, yaw, grasp_z, approach_z, False
                except (ik.IKError, SafetyError):
                    continue
            # 2. Far-half crate fallback: descend at crate centre to in_crate_z (0.08 m), then slide inside crate.
            if in_crate_z > grasp_z + 0.02:
                try:
                    q_src_top = ik.solve(ik.tool_down_T((*source_xy, st.hover_z), yaw), arm.offset, q_now, arm.jmin, arm.jmax)
                    p_enter = ik.plan_line(q_src_top, ik.tool_down_T((*source_xy, in_crate_z), yaw), arm.offset, arm.jmin, arm.jmax)
                    arm.check_path(p_enter, "vision pick: enter crate")
                    p_slide = ik.plan_line(p_enter[-1], ik.tool_down_T((*target.xy, in_crate_z), yaw), arm.offset, arm.jmin, arm.jmax)
                    arm.check_path(p_slide, "vision pick: in-crate slide")
                    p_down = ik.plan_line(p_slide[-1], ik.tool_down_T((*target.xy, grasp_z), yaw), arm.offset, arm.jmin, arm.jmax)
                    arm.check_path(p_down, "vision pick: descend")
                    return target, yaw, grasp_z, in_crate_z, True
                except (ik.IKError, SafetyError):
                    continue
        return None

    def _exit_to_safe(self, target_xy, yaw: float, approach_z: float, via_center: bool, source_xy) -> None:
        arm, st = self.arm, self.arm.st
        arm.line_to((*target_xy, approach_z), yaw=yaw, what="vision pick: backoff lift", speed=self.lift_speed)
        if via_center:
            arm.line_to((*source_xy, approach_z), yaw=yaw, what="vision pick: backoff slide", speed=self.lift_speed)
            arm.line_to((*source_xy, st.hover_z), yaw=yaw, what="vision pick: backoff exit", speed=self.lift_speed)

    def pick(self, color: str) -> PickResult:
        arm, st = self.arm, self.arm.st
        chosen = self._select_candidate(color)
        if chosen is None:
            return PickResult(False, f"no reachable clear {color} piece detected for vision-IK pick", 0)
        target, yaw, grasp_z, approach_z, via_center = chosen
        source_xy = self._scene.source_xy if self._scene is not None else st.source_xy
        if self.on_event is not None:
            self.on_event(
                "vision_pick_target",
                color=color,
                xy=[round(target.xy[0], 4), round(target.xy[1], 4)],
                yaw_deg=round(math.degrees(yaw), 1),
                grasp_z=round(grasp_z, 4),
                approach_z=round(approach_z, 4),
                via_center=via_center,
                clump=target.estimated_count,
            )
        arm.gripper_open()
        arm.require_grip(False)
        if via_center:
            arm.joint_to_pose((*source_xy, st.hover_z), yaw=yaw, what="vision pick: align at crate centre")
            arm.line_to((*source_xy, approach_z), yaw=yaw, what="vision pick: enter crate", speed=self.lift_speed)
            arm.line_to((*target.xy, approach_z), yaw=yaw, what="vision pick: in-crate slide", speed=self.lift_speed)
        else:
            # Already above the crate at hover: transfer directly to (target.xy, approach_z) >= transfer_min_z.
            if arm.is_tool_down() and arm.tcp_xyz()[2] < st.transfer_min_z - 0.005:
                arm.line_to((*arm.tcp_xyz()[:2], st.hover_z), yaw=ik.tool_yaw(arm.tcp_T()), what="vision pick: rise")
            arm.joint_to_pose((*target.xy, approach_z), yaw=yaw, what="vision pick: approach")

        # Stepped, wrench-guarded final descent so touching a neighbor piece triggers a graceful backoff
        # (~18 N) instead of driving into UR's ~100 N PROTECTIVE_STOP.
        pre_z = min(approach_z, max(grasp_z + 0.020, 0.024))
        fz0 = self._wrench_fz(arm.cell)
        if fz0 is not None and pre_z < approach_z - 0.002:
            arm.line_to((*target.xy, pre_z), yaw=yaw, what="vision pick: pre-descend", speed=self.descent_speed)
            fz0 = self._wrench_fz(arm.cell)
            step_zs = [z for z in (0.010, 0.005) if grasp_z + 0.0005 < z < pre_z] + [grasp_z]
            step_speed = min(self.descent_speed, 0.04)
        else:
            step_zs = [grasp_z]
            step_speed = self.descent_speed

        for z_step in step_zs:
            is_final = abs(z_step - grasp_z) <= 1e-4
            try:
                arm.line_to((*target.xy, z_step), yaw=yaw, what="vision pick: descend", speed=step_speed)
            except Exception as exc:
                if "stopped" in str(exc) and "from the target" in str(exc):
                    state = arm.cell.state()
                    pos = arm.tcp_xyz()
                    if state.get("mode") == "ready":
                        if is_final and float(np.linalg.norm(pos - np.array([*target.xy, grasp_z]))) <= 0.006:
                            break
                        self._failed_xy.append((color, float(target.xy[0]), float(target.xy[1])))
                        if self.on_event is not None:
                            self.on_event("vision_soft_contact", color=color, z_mm=round(float(pos[2]) * 1000, 1), why="early stop")
                        self._exit_to_safe(target.xy, yaw, approach_z, via_center, source_xy)
                        return PickResult(False, f"soft contact early stop at z={pos[2] * 1000:.0f}mm", 0)
                raise
            if fz0 is not None:
                fz_now = self._wrench_fz(arm.cell)
                if fz_now is not None and (fz_now - fz0) > self.soft_contact_n:
                    if not is_final:
                        self._failed_xy.append((color, float(target.xy[0]), float(target.xy[1])))
                        if self.on_event is not None:
                            self.on_event(
                                "vision_soft_contact",
                                color=color,
                                z_mm=round(z_step * 1000, 1),
                                delta_fz_n=round(fz_now - fz0, 1),
                            )
                        self._exit_to_safe(target.xy, yaw, approach_z, via_center, source_xy)
                        return PickResult(False, f"soft contact ({fz_now - fz0:.0f}N) at z={z_step * 1000:.0f}mm", 0)
        g = arm.gripper_close()
        arm.line_to((*target.xy, approach_z), yaw=yaw, what="vision pick: lift", speed=self.lift_speed)
        if via_center:
            arm.line_to((*source_xy, approach_z), yaw=yaw, what="vision pick: exit slide to centre", speed=self.lift_speed)
            arm.line_to((*source_xy, st.hover_z), yaw=yaw, what="vision pick: exit crate", speed=self.lift_speed)
        g_after = arm.cell.gripper_state()
        w_after = g_after.get("width")
        held = arm._gripper_holding(g_after) and (
            w_after is None or not math.isfinite(w_after) or float(w_after) >= 0.004
        )
        w_str = f" width={float(w_after) * 1000:.1f}mm" if (w_after is not None and math.isfinite(w_after)) else ""
        if not held:
            self._failed_xy.append((color, float(target.xy[0]), float(target.xy[1])))
            why = f"vision-IK slipped during lift{w_str}" if g.get("grip_detected") else f"vision-IK missed grasp{w_str}"
            return PickResult(False, why, 0)
        return PickResult(True, f"vision-IK pick{w_str}", 0)


class FallbackPicker:
    """Try a primary picker (e.g. GR00T VLA) and fall back to a secondary picker (e.g. VisionIKPicker).

    Only VLA grasp failures or inference/network outages trigger fallback. Robot hardware, safety, IK,
    and interruption faults always propagate so safety guarantees are never bypassed.
    """

    def __init__(
        self,
        arm: Arm,
        primary: PickPolicy | None,
        fallback: PickPolicy,
        sticky_after: int = 2,
        primary_name: str = "groot",
        fallback_name: str = "vision",
        on_fallback=None,
    ) -> None:
        if sticky_after < 0:
            raise ValueError("sticky_after must be >= 0")
        self.arm = arm
        self.primary = primary
        self.fallback = fallback
        self.sticky_after = sticky_after
        self.primary_name = primary_name
        self.fallback_name = fallback_name
        self.on_fallback = on_fallback
        self.primary_failures = 0
        self.sticky = primary is None
        self._scene = None

    def set_scene(self, scene) -> None:
        self._scene = scene
        for p in (self.primary, self.fallback):
            if p is not None and hasattr(p, "set_scene"):
                p.set_scene(scene)

    @staticmethod
    def _is_fatal(exc: BaseException) -> bool:
        if isinstance(exc, (SafetyError, RunInterrupted, KeyboardInterrupt, ik.IKError)):
            return True
        return type(exc).__name__ == "CellError" or any(cls.__name__ == "CellError" for cls in type(exc).__mro__)

    def _recover_to_hover(self) -> None:
        self.arm.guard()
        self.arm.ready()
        self.arm.gripper_open()
        self.arm.require_grip(False)
        source_xy = self._scene.source_xy if self._scene is not None else self.arm.st.source_xy
        self.arm.go((*source_xy, self.arm.st.hover_z), "recover to hover for fallback")

    def pick(self, color: str) -> PickResult:
        if self.sticky or self.primary is None:
            fb = self.fallback.pick(color)
            tag = f"fallback({self.fallback_name}, sticky)"
            return PickResult(fb.ok, f"{tag}: {fb.reason}" if fb.reason else tag, fb.steps)

        primary_steps = 0
        fail_reason = ""
        try:
            res = self.primary.pick(color)
            primary_steps = res.steps
            if res.ok:
                self.primary_failures = 0
                return res
            fail_reason = res.reason or f"{self.primary_name} failed"
        except BaseException as exc:
            if self._is_fatal(exc):
                raise
            fail_reason = f"{type(exc).__name__}: {exc}"

        self.primary_failures += 1
        if self.sticky_after > 0 and self.primary_failures >= self.sticky_after:
            self.sticky = True
        if self.on_fallback is not None:
            self.on_fallback(
                primary=self.primary_name,
                fallback=self.fallback_name,
                color=color,
                reason=fail_reason,
                primary_failures=self.primary_failures,
                sticky=self.sticky,
            )
        self._recover_to_hover()
        fb = self.fallback.pick(color)
        why = f"fallback({self.fallback_name}) after {fail_reason}"
        return PickResult(fb.ok, f"{why}: {fb.reason}" if fb.reason else why, primary_steps + fb.steps)


class GrootPicker:
    """Closed-loop pick with the GR00T policy server (scripts/groot_policy_client.py does the same for a lone task).

    Reads both cameras + joints + gripper, asks the server for a 16-step chunk, runs the first `execution_horizon`
    steps through the clamped servo (to_servo: joint limits, speed, lead, workspace box) with a stationary hold tail
    so the cell's 1 s servo watchdog never fires during network + GPU latency, closes the gripper when the policy
    requests it (threshold 0.30 for real ur3_strict blocks), and stops once the block is lifted by `lift_margin_m`.
    """

    PROMPT = "pick a {color} terminal block and lift it"

    def __init__(self, arm: Arm, policy, hz: float = 15.0, execution_horizon: int = 8, max_steps: int = 900,
                 lift_margin_m: float = 0.03, close_threshold: float = 0.30, hold_tail_s: float = 2.0,
                 pick_timeout_s: float | None = 90.0, sleep=time.sleep, clock=time.monotonic,
                 helpers=None, on_step=None) -> None:
        if (execution_horizon <= 0 or max_steps <= 0 or not math.isfinite(hz) or hz <= 0
                or not 0 < lift_margin_m < math.inf or not 0 < close_threshold <= 1.0
                or not math.isfinite(hold_tail_s) or hold_tail_s < 0
                or (pick_timeout_s is not None and (not math.isfinite(pick_timeout_s) or pick_timeout_s <= 0))):
            raise ValueError("invalid servo timing")
        self.arm, self.policy, self.hz, self.K = arm, policy, hz, execution_horizon
        self.max_steps, self.lift_margin = max_steps, lift_margin_m
        self.close_threshold, self.hold_tail_s, self.pick_timeout_s = close_threshold, hold_tail_s, pick_timeout_s
        self.sleep, self.clock = sleep, clock
        self.h = helpers  # groot_policy_client module (or a stand-in), imported lazily so tests need no pyzmq
        self.on_step = on_step

    def _helpers(self):
        if self.h is None:
            import groot_policy_client as h  # noqa: PLC0415

            self.h = h
        return self.h

    def _with_hold(self, times: list[float], pts: list[list[float]]) -> tuple[list[float], list[list[float]]]:
        if self.hold_tail_s <= 0 or not times:
            return times, pts
        t_end = min(2.9, times[-1] + self.hold_tail_s)
        if t_end <= times[-1] + 1e-3:
            return times, pts
        return [*times, t_end], [*pts, pts[-1]]

    def pick(self, color: str) -> PickResult:
        h, arm, cell = self._helpers(), self.arm, self.arm.cell
        box = None if arm.lim.box_min is None else (arm.lim.box_min, arm.lim.box_max)
        follow_limit = float(getattr(h, "MAX_FOLLOW_ERR", 0.09)) * 2.0
        dt, task = 1.0 / self.hz, self.PROMPT.format(color=color)
        arm.gripper_open()
        arm.require_grip(False)
        t_start = self.clock()
        step, grip_cmd, closed_at_z = 0, 0.0, None
        servo_on, timed_out = False, False
        try:
            while step < self.max_steps:
                arm.guard()
                if self.pick_timeout_s is not None and self.clock() - t_start >= self.pick_timeout_s:
                    timed_out = True
                    break
                st = cell.state()
                if st.get("mode") != "ready":
                    raise SafetyError(f"robot mode {st.get('mode')!r} during pick")
                q = np.array(st["position"], dtype=float)
                grip = h.gripper_01(cell)
                t_call = self.clock()
                action, _ = self.policy.get_action(h.build_obs(cell, q, grip, task))
                lat_s = self.clock() - t_call
                arm.guard()
                joints, grips = np.asarray(action["arm"], float), np.asarray(action["gripper"], float)
                n = min(self.K, self.max_steps - step)
                if (joints.ndim != 3 or joints.shape != (1, joints.shape[1], 6) or joints.shape[1] < n
                        or grips.shape != (1, joints.shape[1], 1)
                        or not np.isfinite(joints).all() or not np.isfinite(grips).all()):
                    raise SafetyError("invalid policy action")
                # End the batch at the first close request, before any predicted lift.
                if grip_cmd < 0.5:
                    close = np.flatnonzero(grips[0, :n, 0] >= self.close_threshold)
                    if close.size:
                        n = int(close[0]) + 1
                chunk, gr = joints[0, :n], grips[0, :n, 0]
                if step == 0 and np.max(np.abs(chunk[0] - q)) > h.MAX_FIRST_STEP_RAD:
                    return PickResult(False, "policy's first action is far from the arm (out-of-distribution scene?)", step)
                try:
                    times, pts = h.to_servo(q, chunk, dt, arm.jmin, arm.jmax, box, arm.offset)
                except RuntimeError as exc:
                    raise SafetyError(str(exc)) from exc
                arm.check_path(pts, "policy path")
                arm.guard()
                if not servo_on:
                    cell.servo_start()
                    servo_on = True
                arm.guard()
                exec_dt = times[-1]
                s_times, s_pts = self._with_hold(times, pts)
                cell.servo(s_times, s_pts)
                # Wait for the commanded motion steps; the hold tail keeps the servo alive while we observe & replan.
                self.sleep(exec_dt)
                arm.guard()
                st_after = cell.state()
                if st_after.get("mode") != "ready":
                    raise SafetyError(f"robot mode {st_after.get('mode')!r} after servo batch")
                q_after = np.array(st_after["position"], dtype=float)
                if float(np.max(np.abs(q_after - np.asarray(pts[-1], float)))) > follow_limit:
                    raise SafetyError("arm did not follow the policy's servo trajectory")
                if self.on_step is not None:
                    self.on_step(step=step, n=n, lat_s=round(lat_s, 3), grip_in=round(grip, 3),
                                 grip_out=round(float(gr[-1]), 3), tcp_z=round(float(arm.tcp_xyz()[2]), 4))
                if gr[-1] >= self.close_threshold and grip_cmd < 0.5:
                    # Refresh a 2.9 s stationary hold so the cell's 1 s servo watchdog survives blocking gripper_close().
                    cell.servo([2.9], [pts[-1]])
                    arm.gripper_close()
                    grip_cmd, closed_at_z = 1.0, float(arm.tcp_xyz()[2])
                step += n
                if closed_at_z is not None and float(arm.tcp_xyz()[2]) >= closed_at_z + self.lift_margin:
                    break
        except BaseException:
            if servo_on:
                try:
                    cell.servo_stop()
                except Exception:
                    pass
                servo_on = False
            raise
        finally:
            if servo_on:
                cell.servo_stop()
        if closed_at_z is None:
            return PickResult(False, "pick timeout" if timed_out else "policy never closed the gripper", step)
        grip_state = cell.gripper_state()
        if float(arm.tcp_xyz()[2]) < closed_at_z + self.lift_margin and grip_state.get("grip_detected"):
            raise SafetyError("policy ended holding a piece without confirming lift")
        held = bool(grip_state.get("grip_detected"))
        return PickResult(held, "" if held else "gripper closed on nothing", step)


def _solve_dls_ik(q_init, offset, p, R, low, high, max_iters: int = 40):
    """Warm-started damped least-squares IK inside [low, high] (matching droid_grasp_test.py)."""
    q = np.clip(np.asarray(q_init, dtype=np.float64), low, high)
    for _ in range(max_iters):
        T = kin.tcp(q, offset)
        dp = p - T[:3, 3]
        drot = kin.rotvec(R @ T[:3, :3].T)
        if float(np.linalg.norm(dp)) < 5e-4 and float(np.linalg.norm(drot)) < 5e-3:
            break
        dq, _ = kin.dls_step(q, offset, 0.6 * np.concatenate([dp, drot]), damping=0.04)
        q = np.clip(q + np.clip(dq, -0.25, 0.25), low, high)
    T = kin.tcp(q, offset)
    return q, float(np.linalg.norm(p - T[:3, 3])), float(np.linalg.norm(kin.rotvec(R @ T[:3, :3].T)))


def _droid_tilt_deg(R: np.ndarray, R_ref: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip(R[:, 2] @ R_ref[:, 2], -1.0, 1.0))))


def _droid_yaw_between(R: np.ndarray, R_ref: np.ndarray) -> float:
    M = R @ R_ref.T
    return math.atan2(float(M[1, 0]), float(M[0, 0]))


def build_droid_obs(cell, q: np.ndarray, g_now: float, task: str, dmap, offset, hist: deque,
                    at: float, helpers=None, img_size: tuple[int, int] = (320, 240),
                    history_s: float = 1.0) -> dict:
    """Capture cam2/cam1 in parallel, maintain 1 s frame history, and build DROID embodiment observation."""
    import concurrent.futures as cf
    import cv2
    from droid_adapter import FRANKA_READY_Q  # noqa: PLC0415

    if helpers is None:
        import groot_policy_client as helpers  # noqa: PLC0415

    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        f_ov = pool.submit(cell.image_array, helpers.CAM_OVERHEAD)
        f_wr = pool.submit(cell.image_array, helpers.CAM_WRIST)
        raw_ov, raw_wr = f_ov.result(), f_wr.result()

    # format_camera_frame returns 640x480 RGB (4:3 centred crop matching training as_recorded).
    ov_rgb = helpers.format_camera_frame(raw_ov, helpers.CAM_OVERHEAD)
    wr_rgb = helpers.format_camera_frame(raw_wr, helpers.CAM_WRIST)
    ov = cv2.resize(ov_rgb, img_size, interpolation=cv2.INTER_AREA)
    wr = cv2.resize(wr_rgb, img_size, interpolation=cv2.INTER_AREA)
    hist.append((at, ov, wr))
    prev = hist[0]
    for entry in hist:
        if at - entry[0] >= history_s - 0.05:
            prev = entry
    T_now = kin.tcp(np.asarray(q, dtype=np.float64), offset)
    return {
        "video": {
            "exterior_image_1_left": np.stack([prev[1], ov])[None],
            "wrist_image_left": np.stack([prev[2], wr])[None],
        },
        "state": {
            "eef_9d": dmap.to_droid(T_now).astype(np.float32)[None, None],
            "gripper_position": np.array([[[float(g_now)]]], dtype=np.float32),
            "joint_position": FRANKA_READY_Q.astype(np.float32)[None, None],
        },
        "language": {"annotation.language.language_instruction": [[task]]},
    }


class DroidGrootPicker:
    """Closed-loop pick with the DROID-embodiment GR00T fine-tune (droid_mix_3k, checkpoint-3000).

    Uses `droid_frame_const.frame_map()` (UR3 <-> DROID eef_9d), 320x240 RGB 1 s frame history,
    warm-started DLS IK inside workspace/joint/tilt/yaw/step limits, 2-turn close debounce + z-gate,
    and a verified straight-line post-close lift. On miss or inference timeout, returns PickResult(False)
    so FallbackPicker can cleanly recover and delegate to VisionIKPicker.
    """

    PROMPT = "pick up the {color} terminal block"

    def __init__(
        self,
        arm: Arm,
        policy,
        hz: float = 15.0,
        execution_horizon: int = 8,
        max_steps: int = 450,
        lift_margin_m: float = 0.03,
        close_threshold: float = 0.40,
        close_z_gate: float = 0.035,
        grip_lookahead: int = 7,
        z_floor: float = 0.004,
        xy_box: float = 0.16,
        z_up: float = 0.04,
        max_delta_deg: float = 55.0,
        max_delta_wrist_deg: float = 75.0,
        max_step_deg: float = 2.0,
        max_tilt_deg: float = 12.0,
        max_yaw_deg: float = 60.0,
        hold_tail_s: float = 2.0,
        pick_timeout_s: float | None = 45.0,
        miss_width_m: float = 0.004,
        sleep=time.sleep,
        clock=time.monotonic,
        helpers=None,
        obs_builder=None,
        on_step=None,
    ) -> None:
        if (execution_horizon <= 0 or max_steps <= 0 or not math.isfinite(hz) or hz <= 0
                or not 0 < lift_margin_m < math.inf or not 0 < close_threshold <= 1.0
                or not math.isfinite(hold_tail_s) or hold_tail_s < 0
                or (pick_timeout_s is not None and (not math.isfinite(pick_timeout_s) or pick_timeout_s <= 0))):
            raise ValueError("invalid droid servo timing")
        import droid_frame_const as dfc  # noqa: PLC0415

        self.arm, self.policy, self.hz, self.K = arm, policy, hz, execution_horizon
        self.max_steps, self.lift_margin = max_steps, lift_margin_m
        self.close_threshold, self.close_z_gate = close_threshold, close_z_gate
        self.grip_lookahead, self.z_floor, self.xy_box, self.z_up = grip_lookahead, z_floor, xy_box, z_up
        self.max_delta_deg, self.max_delta_wrist_deg = max_delta_deg, max_delta_wrist_deg
        self.max_step_deg, self.max_tilt_deg, self.max_yaw_deg = max_step_deg, max_tilt_deg, max_yaw_deg
        self.hold_tail_s, self.pick_timeout_s, self.miss_width_m = hold_tail_s, pick_timeout_s, miss_width_m
        self.sleep, self.clock = sleep, clock
        self.h = helpers
        self.obs_builder = obs_builder
        self.on_step = on_step
        self.dmap = dfc.frame_map()
        self.offset = dfc.tool_offset()

    def _helpers(self):
        if self.h is None:
            import groot_policy_client as h  # noqa: PLC0415

            self.h = h
        return self.h

    def _with_hold(self, times: list[float], pts: list[list[float]]) -> tuple[list[float], list[list[float]]]:
        if self.hold_tail_s <= 0 or not times:
            return times, pts
        t_end = min(2.9, times[-1] + self.hold_tail_s)
        if t_end <= times[-1] + 1e-3:
            return times, pts
        return [*times, t_end], [*pts, pts[-1]]

    def _limit_pose(self, p: np.ndarray, R: np.ndarray, p_lo, p_hi, R_hold) -> tuple[np.ndarray, np.ndarray, list[str]]:
        flags: list[str] = []
        p2 = np.clip(p, p_lo, p_hi)
        if not np.allclose(p2, p):
            flags.append("box")
        dyaw = _droid_yaw_between(R, R_hold)
        dyaw_c = float(np.clip(dyaw, -math.radians(self.max_yaw_deg), math.radians(self.max_yaw_deg)))
        if _droid_tilt_deg(R, R_hold) > self.max_tilt_deg or dyaw_c != dyaw:
            flags.append("rot")
            R = kin.Rz(dyaw_c) @ R_hold
        return p2, R, flags

    def pick(self, color: str) -> PickResult:
        h, arm, cell = self._helpers(), self.arm, self.arm.cell
        follow_limit = float(getattr(h, "MAX_FOLLOW_ERR", 0.09)) * 2.0
        dt, task = 1.0 / self.hz, self.PROMPT.format(color=color)
        arm.gripper_open()
        arm.require_grip(False)

        q0 = arm.q()
        T_hold = kin.tcp(q0, self.offset)
        p0, R_hold = T_hold[:3, 3], T_hold[:3, :3].copy()
        p_lo = np.array([p0[0] - self.xy_box, p0[1] - self.xy_box, self.z_floor], dtype=np.float64)
        p_hi = np.array([p0[0] + self.xy_box, p0[1] + self.xy_box, p0[2] + self.z_up], dtype=np.float64)
        if arm.lim.box_min is not None and arm.lim.box_max is not None:
            p_lo = np.maximum(p_lo, arm.lim.box_min)
            p_hi = np.minimum(p_hi, arm.lim.box_max)
            p_lo[2] = max(p_lo[2], self.z_floor)
        d = np.full(6, math.radians(self.max_delta_deg))
        d[5] = math.radians(self.max_delta_wrist_deg)
        q_lo = np.maximum(q0 - d, arm.jmin + 0.02)
        q_hi = np.minimum(q0 + d, arm.jmax - 0.02)
        step_cap = math.radians(self.max_step_deg)

        hist: deque = deque(maxlen=64)
        t_start = self.clock()
        step, close_votes, closed_at_z = 0, 0, None
        xy_at_close: np.ndarray | None = None
        servo_on, timed_out = False, False
        ik_fail_reason: str | None = None
        try:
            while step < self.max_steps:
                arm.guard()
                if self.pick_timeout_s is not None and self.clock() - t_start >= self.pick_timeout_s:
                    timed_out = True
                    break
                st = cell.state()
                if st.get("mode") != "ready":
                    raise SafetyError(f"robot mode {st.get('mode')!r} during pick")
                q = np.array(st["position"], dtype=float)
                T_now = kin.tcp(q, self.offset)
                z_now = float(T_now[2, 3])
                if np.any(T_now[:3, 3] < p_lo - 0.015) or np.any(T_now[:3, 3] > p_hi + 0.015):
                    return PickResult(False, "droid tool drifted outside pick box", step)
                grip = h.gripper_01(cell)
                at = self.clock()
                if self.obs_builder is not None:
                    obs = self.obs_builder(cell, q, grip, task, self.dmap, self.offset, hist, at)
                else:
                    obs = build_droid_obs(cell, q, grip, task, self.dmap, self.offset, hist, at, helpers=h)
                t_call = self.clock()
                action, _ = self.policy.get_action(obs)
                lat_s = self.clock() - t_call
                arm.guard()
                eef = np.asarray(action.get("eef_9d"), float)
                grips = np.asarray(action.get("gripper_position"), float)
                n = min(self.K, self.max_steps - step)
                if (eef.ndim != 3 or eef.shape[0] < 1 or eef.shape[1] < n or eef.shape[2] != 9
                        or grips.ndim != 3 or grips.shape[0] < 1 or grips.shape[1] < n or grips.shape[2] != 1
                        or not np.isfinite(eef).all() or not np.isfinite(grips).all()):
                    raise SafetyError("invalid droid policy action")

                eef_seq, grip_seq = eef[0], grips[0, :, 0]
                g_plan = float(grip_seq[min(self.grip_lookahead, len(grip_seq) - 1)])
                veto = None
                should_close = False
                if g_plan >= self.close_threshold:
                    if z_now <= self.z_floor + self.close_z_gate:
                        close_votes += 1
                    else:
                        close_votes = 0
                        veto = f"close gated at z={z_now * 1000:.0f}mm"
                else:
                    close_votes = 0
                if close_votes >= 2:
                    should_close = True

                q_k, pts, flags_all, ik_bad = q.copy(), [], set(), 0
                for k in range(n):
                    p_t, R_t = self.dmap.from_droid(eef_seq[k])
                    p_t, R_t, flags = self._limit_pose(p_t, R_t, p_lo, p_hi, R_hold)
                    flags_all.update(flags)
                    q_new, e_pos, _ = _solve_dls_ik(q_k, self.offset, p_t, R_t, q_lo, q_hi)
                    ik_bad += int(e_pos > 0.01)
                    q_k = q_k + np.clip(q_new - q_k, -step_cap, step_cap)
                    pts.append(q_k.tolist())
                if ik_bad > n // 2:
                    ik_fail_reason = f"droid IK failed for {ik_bad}/{n} targets"
                    break

                times = [(k + 1) * dt for k in range(n)]
                arm.check_path(pts, "droid policy path")
                arm.guard()
                if not servo_on:
                    cell.servo_start()
                    servo_on = True
                arm.guard()
                exec_dt = times[-1]
                s_times, s_pts = self._with_hold(times, pts)
                cell.servo(s_times, s_pts)
                self.sleep(exec_dt)
                arm.guard()
                st_after = cell.state()
                if st_after.get("mode") != "ready":
                    raise SafetyError(f"robot mode {st_after.get('mode')!r} after droid servo batch")
                q_after = np.array(st_after["position"], dtype=float)
                if float(np.max(np.abs(q_after - np.asarray(pts[-1], float)))) > follow_limit:
                    raise SafetyError("arm did not follow the droid policy's servo trajectory")
                if self.on_step is not None:
                    self.on_step(
                        step=step, n=n, lat_s=round(lat_s, 3), grip_in=round(grip, 3),
                        g_plan=round(g_plan, 3), tcp_z=round(float(arm.tcp_xyz()[2]), 4),
                        limits=sorted(flags_all), veto=veto,
                    )
                step += n
                if should_close:
                    cell.servo([2.9], [pts[-1]])
                    arm.gripper_close()
                    closed_at_z = float(arm.tcp_xyz()[2])
                    xy_at_close = arm.tcp_xyz()[:2].copy()
                    break
        except BaseException:
            if servo_on:
                try:
                    cell.servo_stop()
                except Exception:
                    pass
                servo_on = False
            raise
        finally:
            if servo_on:
                cell.servo_stop()

        if ik_fail_reason is not None:
            return PickResult(False, ik_fail_reason, step)
        if closed_at_z is None:
            return PickResult(False, "pick timeout" if timed_out else "droid policy never closed the gripper", step)

        gs = cell.gripper_state()
        width = gs.get("width")
        held = bool(gs.get("grip_detected")) and (width is None or not math.isfinite(width) or width >= self.miss_width_m)
        if not held:
            return PickResult(False, "gripper closed on nothing", step)

        # Verified straight-up lift with orientation held (outside servo watchdog).
        lift_z = min(max(closed_at_z + self.lift_margin + 0.02, arm.st.hover_z), float(p_hi[2]))
        if lift_z < closed_at_z + self.lift_margin:
            lift_z = closed_at_z + self.lift_margin
        assert xy_at_close is not None
        arm.line_to((float(xy_at_close[0]), float(xy_at_close[1]), lift_z), yaw=ik.tool_yaw(arm.tcp_T()), what="droid pick: lift")
        gs_after = cell.gripper_state()
        width_after = gs_after.get("width")
        still_held = bool(gs_after.get("grip_detected")) and (
            width_after is None or not math.isfinite(width_after) or width_after >= self.miss_width_m
        )
        return PickResult(still_held, "droid pick lifted" if still_held else "piece slipped during lift", step)


class NullInspector:
    """No defect check: every block is what was asked for and good. Only for dry runs / tests."""

    def inspect(self, expected_color: str, needed: list[str]) -> Verdict:
        return Verdict(expected_color, False, 1.0, "kit" if expected_color in needed else "return_to_source", "no inspection")


class HttpInspector:
    """Report infrastructure failures separately so the run can retry without discarding stock."""

    def __init__(self, cell, url: str = "http://127.0.0.1:8090", cameras=("cam1", "cam2"), timeout_s: float = 60.0) -> None:
        self.cell, self.url, self.cameras, self.timeout_s = cell, url, cameras, timeout_s

    def inspect(self, expected_color: str, needed: list[str]) -> Verdict:
        try:
            import defect_inspector_client as dic  # noqa: PLC0415

            frames = [(cam, bytes(self.cell.image(cam))) for cam in self.cameras]
            r = dic.inspect_images(self.url, frames, needed_colors=needed, expected_color=expected_color, timeout_s=self.timeout_s)
            if (type(r["is_defective"]) is not bool or type(r["confidence"]) not in (int, float)
                    or not 0 <= r["confidence"] <= 1 or r["decision"] not in ("kit", "reject", "return_to_source")):
                raise ValueError("malformed inspection response")
            return Verdict(str(r["color"]), r["is_defective"], float(r["confidence"]), r["decision"], str(r.get("reason", "")))
        except Exception as exc:  # noqa: BLE001 - the inspector must never crash a run
            return Verdict("unknown", True, 0.0, "reject", f"inspector failed ({type(exc).__name__}: {exc})", unavailable=True)


# ============================================================================= run
class Phase(str, Enum):
    IDLE = "idle"
    OBSERVE = "observe"
    CHOOSE = "choose"
    HOVER = "hover"
    PICK = "pick"
    INSPECT = "inspect"
    PLACE_KIT = "place_kit"
    PLACE_REJECT = "place_reject"
    RETURN_SOURCE = "return_source"
    SCRAMBLE = "scramble"
    NEEDS_RESET = "needs_reset"
    DONE = "done"
    FAILED = "failed"
    STOPPED = "stopped"


@dataclass
class RunConfig:
    time_limit_s: float = 600.0  # the demo is 10 minutes
    max_picks: int = 24
    max_resets: int = 2
    max_consecutive_misses: int = 3
    max_color_failures: int = 2  # a colour that failed this many times in a row is deprioritised
    max_box_shift_m: float = 0.06  # a detected box centre farther than this from its nominal place is not believed
    max_unreliable_views: int = 2  # observations in a row where the crate could not be found
    require_inspect_pose: bool = False  # True for real runs: the held piece must be shown to the head camera
    detect_bins_at_start: bool = False  # True: globally detect all 3 bin centres from cam2 once at startup
    observe_at_hover: bool = False  # True: observe/count pieces from hover over grey box (e.g. wrist cam1)
    reset_on_error: bool = False  # True: on non-interrupt fault, drop held piece over crate and park home
    recover_protective_stop: bool = False  # True: call cell.recover() before safe reset when mode == 'protective_stop'
    recover_retry_delay_s: float = 2.0  # UR enforces a 5 s unlock cooldown after protective_stop
    scramble_after_misses: int = 1  # consecutive misses before scrambling (unblocked picks retry faster when >= 2)


@dataclass
class RunResult:
    success: bool
    reason: str
    kit: dict[str, int]
    rejected: dict[str, int]
    picks: int
    elapsed_s: float


def choose_color(remaining, observed, failures=None, max_failures: int = 2) -> tuple[str, str] | None:
    """Which colour to ask the VLA for. Returns (colour, why) or None (nothing usable: the box needs a reset).

    1. the colour requested the most that is still needed AND seen in the grey box (ties: the one seen more);
    2. else the needed colour seen the most in the grey box;
    3. else None.
    A colour that failed `max_failures` times in a row is skipped while another usable colour exists.
    """
    failures = failures or {}
    needed = [c for c in COLORS if remaining.get(c, 0) > 0]
    seen = [c for c in needed if observed.get(c, 0) > 0]
    if not seen:
        return None
    fresh = [c for c in seen if failures.get(c, 0) < max_failures]
    usable = fresh or seen
    top = max(remaining[c] for c in needed)
    most_requested = [c for c in usable if remaining[c] == top]
    if most_requested:
        c = max(most_requested, key=lambda c: (observed[c], -COLORS.index(c)))
        return c, f"most requested ({remaining[c]} still needed, {observed[c]} seen)"
    c = max(usable, key=lambda c: (observed[c], remaining[c], -COLORS.index(c)))
    return c, f"most visible of the needed ({observed[c]} seen, {remaining[c]} still needed)"


class NoReset:
    """Placeholder for the reset logic (bring pieces back into reach / ask the judges to reshuffle). Never resets."""

    def reset(self, scene) -> bool:
        return False


class VisionScrambler:
    """Closed-jaw inward drag to pull unreachable or edge pieces toward the crate centre.

    Runs on a fresh reliable camera observation when the gripper is confirmed empty:
    closes jaws at crate hover, enters crate vertically at centre (z = 0.08 m), slides over the target piece,
    descends to contact_z (4 mm), drags toward the crate centre (up to 8 cm), lifts, exits at centre, and opens.
    """

    def __init__(
        self,
        arm: Arm,
        log: EventLog,
        contact_z: float = 0.00175,
        approach_z: float = 0.080,
        stroke_m: float = 0.07,
        speed: float = 0.04,
        soft_contact_n: float = 18.0,
    ) -> None:
        self.arm, self.log = arm, log
        self.contact_z = float(contact_z)
        self.approach_z = float(approach_z)
        self.stroke_m = float(stroke_m)
        self.speed = float(speed)
        self.soft_contact_n = float(soft_contact_n)

    @staticmethod
    def _housing_clear(xy, yaw: float, centres) -> bool:
        """Check whether the closed gripper housing/rim (±60 mm along closing axis tool +Y, ±25 mm along slim axis tool +X)
        stays inside the grey crate inner walls for every reference crate centre."""
        ux, uy = math.sin(yaw), -math.cos(yaw)
        vx, vy = math.cos(yaw), math.sin(yaw)
        half_rail, half_slim = 0.060, 0.025
        corners = (
            (xy[0] + s1 * half_rail * ux + s2 * half_slim * vx,
             xy[1] + s1 * half_rail * uy + s2 * half_slim * vy)
            for s1 in (1.0, -1.0)
            for s2 in (1.0, -1.0)
        )
        corners = tuple(corners)
        return all(
            abs(fx - cx) <= 0.105 and abs(fy - cy) <= 0.155
            for cx, cy in centres
            for fx, fy in corners
        )

    def _plan(self, scene, color: str):
        if not scene.reliable:
            return None
        pieces = getattr(scene, "pieces", ())
        matching = [p for p in pieces if p.color == color]
        if not matching:
            return None
        arm, st = self.arm, self.arm.st
        centre = np.asarray(scene.source_xy, dtype=float)
        centres = (tuple(centre), tuple(st.source_xy))
        contact_z = max(self.contact_z, arm.lim.min_tool_z)
        approach_z = max(self.approach_z, contact_z + 0.03)
        hover = (*centre, st.hover_z)
        cur_yaw = ik.tool_yaw(arm.tcp_T()) if arm.is_tool_down() else st.yaw
        # Prefer dragging pieces farther from the crate centre inward.
        ordered = sorted(matching, key=lambda p: float(np.linalg.norm(np.asarray(p.xy) - centre)), reverse=True)
        for p in ordered:
            p_xy = np.asarray(p.xy, dtype=float)
            delta = centre - p_xy
            dist = float(np.linalg.norm(delta))
            if dist < 0.02:
                continue
            unit_in = delta / dist
            # Align gripper closing direction (tool +Y = (sin(yaw), -cos(yaw))) parallel to the nearest crate wall:
            # - near +-Y wall (wall runs along X): yaw = +-pi/2 so closing rail runs along X, slim face faces +-Y wall
            # - near +-X wall (wall runs along Y): yaw = 0 / pi so closing rail runs along Y, slim face faces +-X wall
            dx_rel = abs(p_xy[0] - centre[0]) / 0.115
            dy_rel = abs(p_xy[1] - centre[1]) / 0.165
            y_wall_yaws = sorted((math.pi / 2, -math.pi / 2), key=lambda y: abs(float(ik.wrap_pi(y - cur_yaw))))
            x_wall_yaws = sorted((0.0, math.pi), key=lambda y: abs(float(ik.wrap_pi(y - cur_yaw))))
            y_opts = [(y, "y") for y in y_wall_yaws]
            x_opts = [(y, "x") for y in x_wall_yaws]
            wall_yaws = (y_opts + x_opts) if dy_rel >= dx_rel else (x_opts + y_opts)
            for yaw, wall in wall_yaws:
                try:
                    seed = ik.solve(ik.tool_down_T(hover, yaw), arm.offset, arm.q(), arm.jmin, arm.jmax)
                except ik.IKError:
                    continue
                # Prefer starting on top of or slightly inward from the piece so the housing never clips any crate wall.
                for off_m in (0.0, 0.012, 0.024, 0.036, -0.008):
                    start_xy = p_xy + unit_in * off_m
                    if not self._housing_clear(start_xy, yaw, centres):
                        continue
                    rem = float(np.linalg.norm(centre - start_xy))
                    if rem < 0.02:
                        continue
                    end_xy = start_xy + unit_in * min(rem, self.stroke_m)
                    if not self._housing_clear(end_xy, yaw, centres):
                        continue
                    path = [
                        (*centre, approach_z),
                        (*start_xy, approach_z),
                        (*start_xy, contact_z),
                        (*end_xy, contact_z),
                        (*end_xy, approach_z),
                        (*centre, approach_z),
                        hover,
                    ]
                    q = seed
                    try:
                        for xyz in path:
                            seg = ik.plan_line(q, ik.tool_down_T(xyz, yaw), arm.offset, arm.jmin, arm.jmax)
                            arm.check_path(seg, "scramble")
                            q = seg[-1]
                        return p, start_xy, end_xy, path, yaw, wall
                    except (ik.IKError, SafetyError):
                        continue
        return None

    def scramble(self, scene, color: str) -> bool:
        plan = self._plan(scene, color)
        if plan is None:
            self.log.event("scramble_skipped", color=color, reason="no reachable drag path for visible piece")
            return False
        _, start_xy, end_xy, path, yaw, wall = plan
        self.arm.require_grip(False)
        self.arm.go(path[-1], "scramble hover", yaw=yaw)
        closed = self.arm.gripper_close()
        self.arm.require_grip(False)
        w = closed.get("width")
        if w is not None and math.isfinite(w) and float(w) > 0.005:
            self.arm.gripper_open()
            raise SafetyError(f"scramble requires closed empty jaws (width={float(w)*1000:.1f} mm)")
        self.log.event(
            "scramble",
            color=color,
            start=np.round(start_xy, 3).tolist(),
            end=np.round(end_xy, 3).tolist(),
            contact_z=round(float(path[2][2]), 4),
            yaw_deg=round(math.degrees(yaw), 1),
            wall=wall,
        )
        try:
            self.arm.line_to(path[0], yaw=yaw, what="scramble enter")
            self.arm.line_to(path[1], yaw=yaw, what="scramble extend")
            # Wrench-guarded stepped descent to contact_z so touching a piece stops gently instead of protective_stop.
            contact_z = float(path[2][2])
            fz0 = VisionIKPicker._wrench_fz(self.arm.cell)
            drag_z = contact_z
            if fz0 is not None and float(path[1][2]) > contact_z + 0.018:
                pre_z = max(contact_z + 0.016, 0.022)
                self.arm.line_to((*start_xy, pre_z), yaw=yaw, what="scramble pre-contact", speed=self.speed)
                fz0 = VisionIKPicker._wrench_fz(self.arm.cell)
                step_zs = [z for z in (0.014, 0.011, 0.008, 0.005) if contact_z + 0.0005 < z < pre_z] + [contact_z]
                step_speed = min(self.speed, 0.025)
            else:
                step_zs = [contact_z]
                step_speed = self.speed
            aborted_contact = False
            for z_step in step_zs:
                try:
                    self.arm.line_to((*start_xy, z_step), yaw=yaw, what="scramble contact", speed=step_speed)
                except Exception as exc:
                    if "stopped" in str(exc) and "from the target" in str(exc):
                        st_now = self.arm.cell.state()
                        if st_now.get("mode") == "ready" and float(np.linalg.norm(self.arm.tcp_xyz() - np.array([*start_xy, z_step]))) <= 0.015:
                            drag_z = max(float(self.arm.tcp_xyz()[2]), contact_z)
                            break
                    raise
                if fz0 is not None:
                    fz_now = VisionIKPicker._wrench_fz(self.arm.cell)
                    if fz_now is not None and (fz_now - fz0) > self.soft_contact_n:
                        self.log.event("scramble_soft_contact", color=color, z_mm=round(z_step * 1000, 1), delta_fz_n=round(fz_now - fz0, 1))
                        # Touched the top of the block — stop descending further and drag horizontally at this height!
                        drag_z = max(float(self.arm.tcp_xyz()[2]), contact_z)
                        break
            if not aborted_contact:
                drag_goal = (*end_xy, drag_z)
                try:
                    self.arm.line_to(drag_goal, yaw=yaw, what="scramble drag", speed=self.speed)
                except Exception as exc:
                    if "stopped" in str(exc) and "from the target" in str(exc):
                        st_now = self.arm.cell.state()
                        if st_now.get("mode") == "ready" and float(np.linalg.norm(self.arm.tcp_xyz() - np.asarray(drag_goal))) <= 0.025:
                            pass
                        else:
                            raise
                    else:
                        raise
                self.arm.line_to(path[4], yaw=yaw, what="scramble lift")
            else:
                self.arm.line_to(path[1], yaw=yaw, what="scramble backoff")
            self.arm.line_to(path[5], yaw=yaw, what="scramble centre")
            self.arm.line_to(path[6], yaw=yaw, what="scramble hover")
        finally:
            try:
                if self.arm.cell.state().get("mode") == "ready":
                    self.arm.gripper_open()
            except Exception:
                pass
        return True


class EventLog:
    """events.jsonl (one line per event) + status.json (latest state, for the UI), both in `run_dir`."""

    def __init__(self, run_dir: Path | None, clock: Callable[[], float] = time.monotonic, echo: bool = True) -> None:
        self.dir, self.clock, self.echo, self.t0 = run_dir, clock, echo, clock()
        if run_dir is not None:
            run_dir.mkdir(parents=True, exist_ok=True)
            self._f = open(run_dir / "events.jsonl", "a")

    def event(self, kind: str, **data) -> None:
        rec = {"t": round(self.clock() - self.t0, 2), "event": kind, **data}
        if self.dir is not None:
            self._f.write(json.dumps(rec, default=str) + "\n")
            self._f.flush()
        if self.echo:
            print(f"[{rec['t']:7.1f}s] {kind:14s} " + " ".join(f"{k}={v}" for k, v in data.items()))

    def status(self, **data) -> None:
        if self.dir is not None:
            tmp = self.dir / "status.json.tmp"
            tmp.write_text(json.dumps({"t": round(self.clock() - self.t0, 2), **data}, default=str))
            tmp.replace(self.dir / "status.json")

    def close(self) -> None:
        if self.dir is not None:
            self._f.close()


class RunInterrupted(Exception):
    """Cancellation or deadline reached, including during a blocking move."""


class KittingRun:
    def __init__(self, arm: Arm, picker: PickPolicy, inspector: Inspector, need: dict[str, int], cfg: RunConfig | None = None,
                 log: EventLog | None = None, stop: threading.Event | None = None, clock=time.monotonic,
                 scenes=None, resetter=None, scrambler=None, bin_detector=None) -> None:
        self.arm, self.picker, self.inspector = arm, picker, inspector
        self.cfg, self.log, self.stop, self.clock = cfg or RunConfig(), log or EventLog(None), stop or threading.Event(), clock
        if not need or any(c not in STOCK or type(n) is not int or not 0 < n <= STOCK[c] for c, n in need.items()):
            raise ValueError("invalid recipe")
        if not math.isfinite(self.cfg.time_limit_s) or self.cfg.time_limit_s <= 0:
            raise ValueError("invalid time limit")
        self.need = Counter(need)
        self.remaining = Counter(need)
        self.kit: Counter = Counter()
        self.rejected: Counter = Counter()
        self.stock = Counter(STOCK)  # our own tally of what is left in the source bin (used when there is no camera)
        self.scenes = scenes if scenes is not None else BookkeepingScene(arm.st, self.stock)
        self.resetter = resetter or NoReset()
        self.scrambler = scrambler
        self.bin_detector = bin_detector
        self.failures: Counter = Counter()
        self.picks = 0
        self.phase = Phase.IDLE
        self.t0 = clock()
        self.scene = None

    # -- helpers
    def _set(self, phase: Phase, **info) -> None:
        if phase not in (Phase.DONE, Phase.FAILED, Phase.STOPPED, Phase.NEEDS_RESET):
            self._guard()
        self.phase = phase
        self.log.status(phase=phase.value, need=dict(self.need), kit=dict(self.kit), rejected=dict(self.rejected),
                        picks=self.picks, elapsed_s=round(self.clock() - self.t0, 1), **info)

    def _park_for_overhead(self) -> None:
        arm, st = self.arm, self.arm.st
        q_obs = None if st.observe_joints is None else np.array(st.observe_joints)
        if q_obs is None:
            q_obs = arm.home_joints()
        if q_obs is not None and float(np.max(np.abs(arm.q() - q_obs))) > 0.05:
            arm.go_joints(q_obs, "to observe pose")

    def _fit_source_reach(self, source_xy, kit_xy, reject_xy) -> tuple[tuple[float, float], list[str]]:
        """Check preflight; if only source hover/travel sits slightly past UR3 reach, pull inward <= 4 cm toward base."""
        arm = self.arm
        source_xy = tuple(map(float, source_xy))
        problems = arm.preflight(source_xy, kit_xy, reject_xy)
        if problems and all(p.startswith("source ") for p in problems):
            r = math.hypot(*source_xy)
            if r > 0.10:
                ux, uy = source_xy[0] / r, source_xy[1] / r
                for step_mm in range(5, 45, 5):
                    cand = (source_xy[0] - ux * (step_mm / 1000.0), source_xy[1] - uy * (step_mm / 1000.0))
                    if not arm.preflight(cand, kit_xy, reject_xy):
                        self.log.event("source_hover_clamped", detected=np.round(source_xy, 3).tolist(),
                                       clamped=np.round(cand, 3).tolist(), inward_mm=step_mm)
                        return cand, []
        return source_xy, problems

    def _detect_bins_once(self) -> None:
        """Park out of cam2's view once at startup, detect all 3 bin centres globally, verify reachability, and lock in."""
        detector = self.bin_detector or getattr(self.scenes, "detect_bins", None)
        if detector is None:
            raise SafetyError("startup bin detection requested, but no overhead camera detector is configured")
        arm, st = self.arm, self.arm.st
        self._set(Phase.OBSERVE, startup_bin_detect=True)
        self._park_for_overhead()
        ws_xy = (
            ((float(arm.lim.box_min[0]), float(arm.lim.box_min[1])), (float(arm.lim.box_max[0]), float(arm.lim.box_max[1])))
            if arm.lim.box_min is not None and arm.lim.box_max is not None
            else None
        )
        scene = detector(ws_xy)
        self.log.event(
            "bins_detected",
            source=np.round(scene.source_xy, 3).tolist(),
            kit=np.round(scene.kit_xy, 3).tolist(),
            reject=np.round(scene.reject_xy, 3).tolist(),
            reliable=scene.reliable,
            notes=scene.notes,
        )
        if not scene.reliable:
            raise SafetyError("startup bin detection unreliable: " + "; ".join(scene.notes))
        kit_xy = tuple(map(float, scene.kit_xy))
        reject_xy = tuple(map(float, scene.reject_xy))
        source_xy, problems = self._fit_source_reach(scene.source_xy, kit_xy, reject_xy)
        if problems:
            raise SafetyError("detected bins failed preflight: " + "; ".join(problems))
        st.source_xy = source_xy
        st.kit_xy = kit_xy
        st.reject_xy = reject_xy

    def _observe(self):
        """Move to observe pose (out of cam2 view, or hover over crate for cam1) and read scene."""
        arm, st = self.arm, self.arm.st
        self._set(Phase.OBSERVE)
        if self.cfg.observe_at_hover:
            arm.go((*st.source_xy, st.hover_z), "to hover observe pose")
        else:
            self._park_for_overhead()
        scene = self.scenes.observe()
        self.log.event("observe", source=np.round(scene.source_xy, 3).tolist(), kit=np.round(scene.kit_xy, 3).tolist(),
                       reject=np.round(scene.reject_xy, 3).tolist(), counts=dict(scene.counts), reliable=scene.reliable,
                       notes=scene.notes)
        if scene.reliable:
            for name, xy, nominal in (("source", scene.source_xy, st.source_xy), ("kit", scene.kit_xy, st.kit_xy),
                                      ("reject", scene.reject_xy, st.reject_xy)):
                d = float(np.linalg.norm(np.subtract(xy, nominal)))
                if np.shape(xy) != (2,) or not math.isfinite(d) or d > self.cfg.max_box_shift_m:
                    raise SafetyError(f"the {name} box is detected {d * 100:.0f} cm from where it should be: not believing it")
            source_xy, problems = self._fit_source_reach(scene.source_xy, scene.kit_xy, scene.reject_xy)
            if problems:
                raise SafetyError("preflight: " + "; ".join(problems))
            scene.source_xy = source_xy
        return scene

    def _hover(self, scene) -> None:
        self._set(Phase.HOVER)
        self.arm.go((*scene.source_xy, self.arm.st.hover_z), "hover above the grey box")

    def _inspect_pose(self) -> None:
        T = self.arm.st.inspect_T()
        if T is None:
            self.log.event("check_pose", note="the check position is not decided yet: inspecting from where the arm is")
        else:
            self.arm.go_T(T, "to the check position")

    def _drop_at(self, xy, top_z: float, what: str) -> None:
        st, arm = self.arm.st, self.arm
        arm.go((*xy, top_z + st.release_clearance_m), what)
        arm.require_grip(True)
        arm.gripper_open()
        arm.require_grip(False)

    def _interruption(self):
        if self.stop.is_set():
            return "stop requested"
        if self.clock() - self.t0 >= self.cfg.time_limit_s:
            return "time limit"
        return None

    def _guard(self):
        reason = self._interruption()
        if reason:
            raise RunInterrupted(reason)

    def _watch(self, finished):
        # cell-api uses a separate socket per call, so stop can interrupt a blocking move.
        while not finished.wait(0.05):
            if self._interruption():
                self._halt()
                return

    def _halt(self):
        with self._halt_lock:
            if self._halted:
                return
            self._halted = True
            for name in ("stop", "gripper_stop"):
                command = getattr(self.arm.cell, name, None)
                if command is not None:
                    try:
                        command()
                    except Exception as exc:
                        self._stop_errors.append(f"{name}: {exc}")

    def _safe_reset(self) -> None:
        """Stop-and-reset fallback on runtime faults: optionally recover from protective_stop (never e-stop),
        lift off contact, return any held piece to the grey crate, open the gripper, and park at observe/home."""
        arm, cell, st = self.arm, self.arm.cell, self.arm.st
        if self.stop.is_set():
            return
        old_guard = arm.guard
        arm.guard = lambda: None
        try:
            state = cell.state()
            mode = state.get("mode")
            recovered_from_pstop = False
            if mode == "protective_stop" and self.cfg.recover_protective_stop:
                self.log.event("reset_recover", from_mode=mode)
                last_exc: Exception | None = None
                for attempt in range(4):
                    try:
                        cell.recover()
                        last_exc = None
                        break
                    except Exception as rec_exc:
                        last_exc = rec_exc
                        if attempt == 3 or self.stop.wait(self.cfg.recover_retry_delay_s):
                            break
                if last_exc is not None:
                    raise last_exc
                self.stop.wait(0.5)
                if self.stop.is_set():
                    return
                state = cell.state()
                mode = state.get("mode")
                recovered_from_pstop = mode == "ready"
            if mode != "ready":
                self.log.event("reset_skipped", reason=f"mode={mode!r}")
                return
            # Lift straight up off contact before any lateral move; if far-crate reach blocks straight-up hover_z,
            # lift to in_crate_z (0.08 m), slide horizontally to crate centre, then lift to hover_z.
            if arm.is_tool_down() and arm.tcp_xyz()[2] < st.hover_z - 0.01:
                if recovered_from_pstop:
                    arm.gripper_open()
                old_min_z = arm.lim.min_tool_z
                arm.lim.min_tool_z = min(old_min_z, float(arm.tcp_xyz()[2]) - 0.002)
                try:
                    cur_xy = arm.tcp_xyz()[:2]
                    cur_yaw = ik.tool_yaw(arm.tcp_T())
                    try:
                        arm.line_to((*cur_xy, st.hover_z), yaw=cur_yaw, speed=0.04, what="reset: lift off contact")
                    except (ik.IKError, SafetyError):
                        mid_z = max(0.080, float(arm.tcp_xyz()[2]) + 0.015)
                        try:
                            arm.line_to((*cur_xy, mid_z), yaw=cur_yaw, speed=0.04, what="reset: lift inside crate")
                            arm.line_to((*st.source_xy, mid_z), yaw=cur_yaw, speed=0.06, what="reset: slide to crate centre")
                        except (ik.IKError, SafetyError):
                            arm.line_to((*st.source_xy, mid_z), yaw=cur_yaw, speed=0.05, what="reset: inward-up exit")
                        arm.line_to((*st.source_xy, st.hover_z), yaw=cur_yaw, speed=0.06, what="reset: exit crate")
                finally:
                    arm.lim.min_tool_z = old_min_z
            gs = cell.gripper_state()
            w = gs.get("width")
            holding = bool(gs.get("grip_detected")) or (w is not None and math.isfinite(w) and 0.004 <= float(w) <= 0.080)
            if holding:
                arm.go((*st.source_xy, st.hover_z), "reset: return held piece to source crate")
                arm.gripper_open()
            elif w is None or not math.isfinite(w) or float(w) < 0.080:
                arm.gripper_open()
            self._park_for_overhead()
            self.log.event("reset_complete", returned_held=holding)
        except Exception as reset_exc:
            self.log.event("reset_failed", why=f"{type(reset_exc).__name__}: {reset_exc}")
        finally:
            arm.guard = old_guard

    def run(self) -> RunResult:
        self.t0 = self.clock()
        self._halt_lock = threading.Lock()
        self._halted, self._stop_errors = False, []
        finished = threading.Event()
        watcher = threading.Thread(target=self._watch, args=(finished,), daemon=True)
        old_guard, self.arm.guard = self.arm.guard, self._guard
        watcher.start()
        try:
            self.log.event("start", need=dict(self.need))
            self._guard()
            self.arm.ready()
            self.arm.require_grip(False)
            if self.cfg.require_inspect_pose and self.arm.st.inspect_xyz is None:
                raise SafetyError("the check position is not decided yet (config/stations.json: inspect_xyz)")
            if self.cfg.detect_bins_at_start:
                self._detect_bins_once()
            return self._loop()
        except (KeyboardInterrupt, Exception) as exc:
            self._halt()
            if isinstance(exc, KeyboardInterrupt):
                reason = "interrupted"
            elif isinstance(exc, RunInterrupted):
                reason = str(exc)
            else:
                reason = self._interruption()
            if not reason:
                kind = "safety" if isinstance(exc, SafetyError) else "ik" if isinstance(exc, ik.IKError) else type(exc).__name__
                reason = f"{kind}: {exc}"
            phase = Phase.STOPPED if reason in ("interrupted", "stop requested") else Phase.FAILED
            if self._stop_errors:
                reason += "; stop unconfirmed: " + "; ".join(self._stop_errors)
            self.log.event("abort", why=reason)
            if self.cfg.reset_on_error and phase == Phase.FAILED and self.picks > 0:
                self._safe_reset()
            return self._end(phase, False, reason)
        finally:
            finished.set()
            watcher.join()
            self.arm.guard = old_guard

    def _loop(self) -> RunResult:
        cfg, misses, unreliable, resets = self.cfg, 0, 0, 0
        missed_color, scramble_now = None, False
        while sum(self.remaining.values()) > 0:
            self._guard()
            if self.picks >= cfg.max_picks:
                return self._end(Phase.FAILED, False, "pick limit")

            scene = self.scene = self._observe()
            self._guard()
            if not scene.reliable:
                unreliable += 1
                if unreliable >= cfg.max_unreliable_views:
                    return self._end(Phase.FAILED, False, "perception unreliable: " + "; ".join(scene.notes))
                continue
            unreliable = 0

            # Refresh perception before scrambling; scramble right away when no clear piece was reachable, or after N misses.
            if missed_color is not None and self.scrambler is not None and resets < cfg.max_resets:
                if scramble_now or misses >= cfg.scramble_after_misses:
                    self._set(Phase.SCRAMBLE, target=missed_color)
                    self.arm.require_grip(False)
                    self._guard()
                    if self.scrambler.scramble(scene, missed_color):
                        resets += 1
                        misses = 0
                        self.failures.pop(missed_color, None)
                        missed_color = None
                        scramble_now = False
                        continue  # the drag invalidated this observation
            missed_color = None
            scramble_now = False
            self._set(Phase.CHOOSE)
            choice = choose_color(self.remaining, scene.counts, self.failures, cfg.max_color_failures)
            if choice is None or misses >= cfg.max_consecutive_misses:
                why = "too many failed picks" if misses >= cfg.max_consecutive_misses else "no needed colour visible"
                self._set(Phase.NEEDS_RESET, seen=dict(scene.counts))
                self.log.event("needs_reset", reason=why, seen=dict(scene.counts), need=dict(self.remaining))
                self._guard()
                if resets < cfg.max_resets and self.resetter.reset(scene):
                    resets += 1
                    misses = 0
                    self.failures.clear()
                    continue
                return self._end(Phase.NEEDS_RESET, False, f"needs reset: {why} (seen {dict(scene.counts)})")
            color, why = choice
            self.log.event("choose", color=color, why=why)

            self._hover(scene)
            self._set(Phase.PICK, target=color)
            self.picks += 1
            self._guard()
            self.arm.require_grip(False)
            if hasattr(self.picker, "set_scene"):
                self.picker.set_scene(scene)
            res = self.picker.pick(color)
            self.log.event("pick", target=color, ok=res.ok, reason=res.reason, steps=res.steps)
            self._guard()
            self.arm.require_grip(res.ok)
            self._hover(scene)  # always back above the grey box centre after the VLA
            if not res.ok:
                misses += 1
                missed_color = color
                scramble_now = res.reason.startswith("no reachable")
                self.failures[color] += 1
                self.arm.gripper_open()
                continue  # retry: observe again, choose again
            gs_hover = self.arm.cell.gripper_state()
            if gs_hover.get("busy") or not self.arm._gripper_holding(gs_hover):
                self.log.event("pick_dropped", target=color, where="hover")
                misses += 1
                missed_color = color
                self.failures[color] += 1
                self.arm.gripper_open()
                continue  # block slipped back into the grey crate while moving to hover
            misses = 0
            self.failures.pop(color, None)

            needed = [c for c, n in self.remaining.items() if n > 0]
            self._set(Phase.INSPECT, target=color)
            self._inspect_pose()
            self._guard()
            self.arm.require_grip(True)
            v = self.inspector.inspect(color, needed)
            self._guard()
            self.arm.require_grip(True)
            if v.unavailable or (not v.is_defective and v.confidence < 0.70):
                self.log.event("inspect_retry", reason=v.reason)
                self._guard()
                v = self.inspector.inspect(color, needed)
                self._guard()
                self.arm.require_grip(True)
                if v.unavailable:
                    raise SafetyError(v.reason or "inspection unavailable")
            self.log.event("inspect", target=color, color=v.color, defective=v.is_defective, conf=round(v.confidence, 2),
                           decision=v.decision, reason=v.reason)
            self._place(v, scene)
            self._hover(scene)  # and back to the grey box centre
        self._guard()
        return self._end(Phase.DONE, True, "kit complete")

    def _place(self, v: Verdict, scene) -> None:
        st, color = self.arm.st, (v.color if v.color in COLORS else None)
        clean = color is not None and v.is_defective is False and 0.70 <= v.confidence <= 1.0
        if clean and v.decision == "kit" and self.remaining[color] > 0:
            self._set(Phase.PLACE_KIT, color=color)
            self._drop_at(scene.kit_xy, st.kit_top_z, "kit")
            self.kit[color] += 1
            self.remaining[color] -= 1
            self.stock[color] -= 1
            self.log.event("placed", where="kit", color=color)
        elif clean and v.decision in ("kit", "return_to_source"):
            self._set(Phase.RETURN_SOURCE, color=color)
            self._drop_at(scene.source_xy, st.source_top_z, "return")
            self.log.event("placed", where="source", color=color)
        else:  # reject: defective, unknown, low confidence, or anything the rules above did not accept
            self._set(Phase.PLACE_REJECT, color=color or "unknown")
            self._drop_at(scene.reject_xy, st.reject_top_z, "reject")
            self.rejected[color or "unknown"] += 1
            if color is not None:
                self.stock[color] -= 1
            self.log.event("placed", where="reject", color=color or "unknown")

        # Commit a confirmed release before retreat, even if the retreat then fails.
        self.arm.line_to((*self.arm.tcp_xyz()[:2], st.travel_z), what="retreat")

    def _end(self, phase: Phase, ok: bool, reason: str) -> RunResult:
        self._set(phase, reason=reason)
        res = RunResult(ok, reason, dict(self.kit), dict(self.rejected), self.picks, round(self.clock() - self.t0, 1))
        self.log.event("end", success=ok, reason=reason, kit=res.kit, rejected=res.rejected, picks=res.picks)
        return res


# ============================================================================= CLI
def load_box(arg) -> tuple[np.ndarray, np.ndarray] | None:
    if arg:
        lo, hi = np.array(arg[:3]), np.array(arg[3:])
    else:
        f = REPO / "config" / "workspace_box.json"
        if not f.exists():
            return None
        d = json.loads(f.read_text())
        lo, hi = np.array(d["min"]), np.array(d["max"])
    if lo.shape != (3,) or hi.shape != (3,) or not np.isfinite([lo, hi]).all() or np.any(lo >= hi):
        raise ValueError("invalid workspace bounds")
    return lo, hi


def load_dotenv(path: Path | None = None) -> None:
    """Populate unset environment variables from a local .env file (never overwrites exported values)."""
    env_path = path or (REPO / ".env")
    if not env_path.exists():
        return
    for raw in env_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            os.environ.setdefault(key, val)


def _load_overhead_p2t(cell, allow_layout_bootstrap: bool, raw_cam2: np.ndarray | None = None):
    """Load overhead pixel->table homography from file, or bootstrap from sim_layout.json if enabled."""
    from scene_perception import PixelToTable  # noqa: PLC0415

    if HOMOGRAPHY_FILE.exists():
        return PixelToTable.load(), str(HOMOGRAPHY_FILE.relative_to(REPO))
    if not allow_layout_bootstrap:
        return None, None
    dataset_crop = False
    try:
        frame = raw_cam2 if raw_cam2 is not None else np.asarray(cell.image_array("cam2"))
        if frame.ndim >= 2:
            h, w = frame.shape[:2]
            dataset_crop = (w != h)
    except Exception:
        dataset_crop = False
    mode = "4:3 dataset crop" if dataset_crop else "1:1 full sensor"
    return PixelToTable.from_cam_overhead(dataset_crop=dataset_crop), f"config/sim_layout.json ({mode} bootstrap)"


def run_check_only(cell, arm: Arm, stations: Stations, box, policy, need: dict[str, int],
                   args: argparse.Namespace) -> int:
    """Read-only readiness check against the live cell and live GR00T server. Never moves the arm."""
    import groot_policy_client as gpc  # noqa: PLC0415
    from scene_perception import count_pieces_wrist, detect_bins_global  # noqa: PLC0415

    report: dict = {"live_ready": True, "blockers": []}
    st = cell.state()
    gs = cell.gripper_state()
    q = np.array(st["position"], dtype=float)
    report["cell"] = {
        "host": args.host,
        "mode": st.get("mode"),
        "moving": bool(st.get("moving")),
        "position_rad": np.round(q, 4).tolist(),
        "tcp_xyz_m": np.round(arm.tcp_xyz(), 4).tolist(),
        "tool_offset_m": np.round(arm.offset[:3, 3], 4).tolist(),
        "gripper_width_m": None if not np.isfinite(gs.get("width", float("nan"))) else round(float(gs["width"]), 4),
        "gripper_01": round(gpc.gripper_01(cell), 3),
        "grip_detected": bool(gs.get("grip_detected")),
    }
    if st.get("mode") != "ready":
        report["blockers"].append(f"robot mode is {st.get('mode')!r} (must be 'ready')")

    cams = {}
    raw_frames: dict[str, np.ndarray] = {}
    for cam in (gpc.CAM_OVERHEAD, gpc.CAM_WRIST):
        t0 = time.monotonic()
        raw = np.asarray(cell.image_array(cam))
        raw_frames[cam] = raw
        fmt = gpc.format_camera_frame(raw, cam)
        cams[cam] = {
            "raw_shape": list(raw.shape),
            "policy_shape": list(fmt.shape),
            "read_s": round(time.monotonic() - t0, 3),
        }
    report["cameras"] = cams

    # Read-only perception diagnostics on current live frames
    wrist_counts, wrist_ok, wrist_notes = count_pieces_wrist(raw_frames[gpc.CAM_WRIST])
    report["wrist_vision"] = {
        "counts": dict(wrist_counts),
        "reliable": wrist_ok,
        "notes": wrist_notes,
    }
    p2t, p2t_source = _load_overhead_p2t(cell, args.homography_from_layout, raw_cam2=raw_frames[gpc.CAM_OVERHEAD])
    if p2t is not None:
        ws_xy = (
            ((float(box[0][0]), float(box[0][1])), (float(box[1][0]), float(box[1][1])))
            if box is not None
            else None
        )
        bin_scene = detect_bins_global(
            raw_frames[gpc.CAM_OVERHEAD],
            p2t,
            workspace_xy=ws_xy,
            nominal_stations=stations,
        )
        report["overhead_bin_detect"] = {
            "homography_source": p2t_source,
            "source_xy": np.round(bin_scene.source_xy, 3).tolist(),
            "kit_xy": np.round(bin_scene.kit_xy, 3).tolist(),
            "reject_xy": np.round(bin_scene.reject_xy, 3).tolist(),
            "counts": dict(bin_scene.counts),
            "pieces_detected": len(bin_scene.pieces),
            "reliable": bin_scene.reliable,
            "notes": bin_scene.notes,
        }

    if policy is not None:
        first_color = next(iter(need))
        if args.vla_mode == "droid":
            import droid_frame_const as dfc  # noqa: PLC0415

            dmap = dfc.frame_map()
            d_off = dfc.tool_offset()
            T_fk = kin.tcp(q, d_off)
            T_cell = kin.pose_to_T(st["tcp_pose"])
            fk_err_mm = float(np.linalg.norm(T_cell[:3, 3] - T_fk[:3, 3]) * 1000.0)
            fk_rot_deg = math.degrees(float(np.linalg.norm(kin.rotvec(T_cell[:3, :3] @ T_fk[:3, :3].T))))
            task = DroidGrootPicker.PROMPT.format(color=first_color)
            hist: deque = deque(maxlen=4)
            t0 = time.monotonic()
            obs = build_droid_obs(cell, q, gpc.gripper_01(cell), task, dmap, d_off, hist, t0, helpers=gpc)
            t_obs = time.monotonic() - t0
            t1 = time.monotonic()
            act, _ = policy.get_action(obs)
            t_pol = time.monotonic() - t1
            eef_act = np.asarray(act["eef_9d"], float)
            gr_act = np.asarray(act["gripper_position"], float)
            p0_m, _ = dmap.from_droid(eef_act[0, 0])
            p15_m, _ = dmap.from_droid(eef_act[0, min(15, eef_act.shape[1] - 1)])
            report["vla"] = {
                "mode": "droid",
                "server": args.groot_server,
                "task": task,
                "fk_err_mm": round(fk_err_mm, 2),
                "fk_rot_deg": round(fk_rot_deg, 2),
                "obs_s": round(t_obs, 3),
                "policy_s": round(t_pol, 3),
                "eef_shape": list(eef_act.shape),
                "gripper_shape": list(gr_act.shape),
                "dp_step0_m": np.round(p0_m - T_fk[:3, 3], 4).tolist(),
                "dp_1s_m": np.round(p15_m - T_fk[:3, 3], 3).tolist(),
                "gripper_range": [round(float(gr_act.min()), 3), round(float(gr_act.max()), 3)],
            }
            if not (np.isfinite(eef_act).all() and np.isfinite(gr_act).all()):
                report["blockers"].append("DROID VLA returned non-finite actions")
            if fk_err_mm > 5.0 or fk_rot_deg > 2.0:
                report["blockers"].append(
                    f"DROID training FK mismatch ({fk_err_mm:.1f} mm, {fk_rot_deg:.1f} deg vs cell tcp_pose)"
                )
        else:
            task = GrootPicker.PROMPT.format(color=first_color)
            t0 = time.monotonic()
            obs = gpc.build_obs(cell, q, gpc.gripper_01(cell), task)
            t_obs = time.monotonic() - t0
            t1 = time.monotonic()
            act, _ = policy.get_action(obs)
            t_pol = time.monotonic() - t1
            arm_act = np.asarray(act["arm"], float)
            gr_act = np.asarray(act["gripper"], float)
            d0 = float(np.max(np.abs(arm_act[0, 0] - q)))
            report["vla"] = {
                "mode": "native",
                "server": args.groot_server,
                "task": task,
                "obs_s": round(t_obs, 3),
                "policy_s": round(t_pol, 3),
                "arm_shape": list(arm_act.shape),
                "gripper_shape": list(gr_act.shape),
                "first_jump_deg": round(math.degrees(d0), 2),
                "gripper_range": [round(float(gr_act.min()), 3), round(float(gr_act.max()), 3)],
            }
            if not (np.isfinite(arm_act).all() and np.isfinite(gr_act).all()):
                report["blockers"].append("VLA returned non-finite actions")
            if d0 > gpc.MAX_FIRST_STEP_RAD:
                report["blockers"].append(
                    f"VLA first action is {math.degrees(d0):.1f} deg from current arm pose "
                    f"(limit {math.degrees(gpc.MAX_FIRST_STEP_RAD):.0f} deg; move to hover pose first)"
                )

    problems = arm.preflight()
    report["preflight_problems"] = problems
    report["blockers"].extend(problems)
    report["config"] = {
        "workspace_box": box is not None,
        "stations_calibrated": stations.calibrated,
        "detect_bins_at_start": args.detect_bins,
        "observe_camera": args.observe_camera,
        "inspect_pose_set": stations.inspect_xyz is not None,
        "overhead_homography": HOMOGRAPHY_FILE.exists(),
        "homography_source": p2t_source,
        "atlas_configs": {c: (args.atlas_root / c / "config.json").exists() for c in COLORS},
    }
    if box is None:
        report["blockers"].append("missing config/workspace_box.json (or --box)")
    if not stations.calibrated and not args.detect_bins:
        report["blockers"].append("config/stations.json missing measured bin positions/heights (or pass --detect-bins)")
    if stations.inspect_xyz is None:
        report["blockers"].append("config/stations.json missing inspect_xyz")
    needs_overhead = args.detect_bins or (args.vision != "none" and args.observe_camera == "cam2")
    if needs_overhead and p2t is None:
        report["blockers"].append(
            "missing config/overhead_homography.json (run scripts/calibrate_overhead.py, or pass --homography-from-layout)"
        )
    if args.inspector == "atlas":
        missing_atlas = [c for c, ok in report["config"]["atlas_configs"].items() if not ok]
        if missing_atlas:
            report["blockers"].append(f"missing atlas configs under {args.atlas_root}: {', '.join(missing_atlas)}")

    report["live_ready"] = not report["blockers"]
    print(json.dumps(report, indent=2))
    return 0 if report["live_ready"] else 1


def main(argv=None) -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--instruction", required=True, help='the colour recipe, e.g. "3 blue, 1 black, 1 beige"')
    ap.add_argument("--vision", choices=("auto", "camera", "none"), default="auto",
                    help="box centres + piece counts from camera (needs homography for cam2), or nominal "
                         "positions + our own tally. auto: camera when calibrated")
    ap.add_argument("--detect-bins", action="store_true",
                    help="park out of cam2 view once at startup, globally detect all 3 bin centres inside workspace_box, and lock them in")
    ap.add_argument("--observe-camera", choices=("cam1", "cam2"), default="cam2",
                    help="camera for per-cycle piece counting: cam2 (park aside, full scene + piece xy for Vision-IK) or cam1 (wrist cam at hover)")
    ap.add_argument("--homography-from-layout", action="store_true",
                    help="bootstrap overhead pixel->table homography from config/sim_layout.json when config/overhead_homography.json is missing")
    ap.add_argument("--sim", action="store_true", help="pure simulation: no network, scripted picker, null inspector")
    ap.add_argument("--execute", action="store_true", help="really move the arm (default: dry run on the live cell, nothing sent)")
    ap.add_argument("--check-only", action="store_true",
                    help="read-only check of live cell, cameras, GR00T server, preflight and configs; moves nothing")
    ap.add_argument("--picker", choices=("auto", "groot", "vision", "scripted"), default="auto",
                    help="pick policy: auto (GR00T VLA with Vision-IK fallback), groot (VLA only), vision (Vision-IK only), or scripted (sim/dry run)")
    ap.add_argument("--vla-mode", choices=("droid", "native"), default="droid",
                    help="GR00T VLA embodiment protocol: droid (droid_mix_3k eef_9d on port 5577, default) or native (new_embodiment joint targets on port 5558/5562)")
    ap.add_argument("--fallback", choices=("none", "vision"), default=None,
                    help="fallback picker if GR00T fails (default: vision for --picker auto, none for --picker groot)")
    ap.add_argument("--vla-fallback-after", type=int, default=2,
                    help="switch permanently to fallback after this many consecutive VLA failures (0 = never sticky)")
    ap.add_argument("--vision-grasp-z", type=float, default=None,
                    help="grasp height in base frame (m) for Vision-IK fallback (default: source_floor_z + 0.018)")
    ap.add_argument("--inspector", choices=("atlas", "http", "none"), default="atlas")
    ap.add_argument("--atlas-root", type=Path, default=REPO / "captures" / "defect-baselines")
    ap.add_argument("--groot-server", default=None,
                    help="GR00T server host:port (env GROOT_SERVER; default 127.0.0.1:5577 for --vla-mode droid, 127.0.0.1:5558 for native)")
    ap.add_argument("--groot-timeout", type=float, default=15.0, help="GR00T request timeout (s)")
    ap.add_argument("--execution-horizon", type=int, default=8, help="steps executed per GR00T action chunk")
    ap.add_argument("--max-pick-steps", type=int, default=900, help="max 15 Hz policy steps per pick attempt")
    ap.add_argument("--close-threshold", type=float, default=None,
                    help="gripper 0..1 command above which VLA closes (default 0.40 for droid, 0.30 for native)")
    ap.add_argument("--inspector-url", default="http://127.0.0.1:8090")
    ap.add_argument("--host", default=os.environ.get("CELL_HOST", "192.168.252.40"))
    ap.add_argument("--box", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"))
    ap.add_argument("--time-limit", type=float, default=600.0)
    ap.add_argument("--no-reset-on-error", action="store_true",
                    help="disable automatic safe reset (return held piece to crate + park home) on mid-run errors")
    ap.add_argument("--no-scramble", action="store_true",
                    help="disable automatic closed-jaw inward scramble on missed/unreachable pieces")
    ap.add_argument("--run-dir", default=None, help="default runs/<timestamp>")
    args = ap.parse_args(argv)
    if args.groot_server is None:
        args.groot_server = os.environ.get("GROOT_SERVER") or (
            "127.0.0.1:5577" if args.vla_mode == "droid" else "127.0.0.1:5558"
        )
    if args.close_threshold is None:
        args.close_threshold = 0.40 if args.vla_mode == "droid" else 0.30
    if args.fallback is None:
        args.fallback = "vision" if args.picker == "auto" else "none"
    if args.vla_fallback_after < 0:
        ap.error("--vla-fallback-after must be >= 0")
    if args.execute and args.check_only:
        ap.error("--execute and --check-only cannot be combined")
    if args.execute and (args.sim or args.picker == "scripted" or args.inspector == "none"):
        ap.error("--execute requires --picker auto|groot|vision and an atlas or HTTP inspector")
    if args.picker == "vision" and args.observe_camera == "cam1":
        ap.error("--picker vision requires --observe-camera cam2 (needs table-frame piece coordinates)")
    if args.detect_bins and args.vision == "none":
        ap.error("--detect-bins cannot be combined with --vision none")
    if not math.isfinite(args.time_limit) or args.time_limit <= 0:
        ap.error("--time-limit must be finite and positive")

    try:
        need = parse_instruction(args.instruction)
    except ValueError as exc:
        ap.error(str(exc))
    stations = Stations.load()
    box = load_box(args.box)
    run_dir = Path(args.run_dir) if args.run_dir else REPO / "runs" / time.strftime("%Y%m%d-%H%M%S")

    prim = None
    if args.sim:
        from fake_cell import FakeCell  # noqa: PLC0415

        try:
            from scripts.motion_primitives import HOME_JOINTS  # noqa: PLC0415
        except ImportError:
            HOME_JOINTS = (-1.4977582, -1.6436947, -1.1903761, -1.8033879, 1.5771850, -0.0740026)
        stations.home_joints = tuple(HOME_JOINTS)
        cell = FakeCell(HOME_JOINTS, crate_xy=stations.source_xy)
        args.picker, args.inspector = "scripted", "none"
        print("SIMULATION: nothing is connected.")
    else:
        token = os.environ.get("CELL_TOKEN", "").strip()
        if not token:
            ap.error("set CELL_TOKEN (or add it to .env)")
        from cell_api import Cell  # noqa: PLC0415

        live = Cell(args.host, token, timeout_s=10.0)
        if args.execute:
            if box is None:
                sys.exit("no workspace box: run scripts/measure_workspace.py first (or --box). Refusing to move the arm.")
            if not stations.calibrated and not args.detect_bins:
                sys.exit("config/stations.json is missing or incomplete: teach bin positions first (docs/pipeline.md) or pass --detect-bins.")
            if stations.inspect_xyz is None:
                sys.exit("the check position is not decided yet: set inspect_xyz (and inspect_yaw) in config/stations.json.")
            needs_overhead = args.detect_bins or args.observe_camera == "cam2"
            if args.vision == "none" or (needs_overhead and not HOMOGRAPHY_FILE.exists() and not args.homography_from_layout):
                sys.exit("no camera calibration: run scripts/calibrate_overhead.py first (or pass --homography-from-layout). Refusing to move the arm.")
            if input("Someone at the emergency stop and the area clear? Enter to start, anything else + Enter quits: ").strip():
                return 0
            cell = live
        elif args.check_only:
            cell = live
        else:
            from fake_cell import FakeCell  # noqa: PLC0415

            st_live = live.state()
            cell = FakeCell(st_live["position"], real=live)
            print(f"DRY RUN: reads the live cell (mode={st_live.get('mode')!r}, cameras, policy); "
                  "every motion is simulated, nothing is sent.")
        try:
            from motion_primitives import MotionPrimitives  # noqa: PLC0415

            prim = MotionPrimitives(cell)
        except ImportError:
            pass

    limits = SafetyLimits(None if box is None else box[0], None if box is None else box[1])
    arm = Arm(cell, stations, limits, prim)
    policy = None
    try:
        wants_groot = args.picker in ("auto", "groot")
        if wants_groot:
            from groot_policy_client import PolicyClient  # noqa: PLC0415

            host, port = args.groot_server.rsplit(":", 1)
            policy = PolicyClient(
                host=host,
                port=int(port),
                timeout_ms=int(args.groot_timeout * 1000),
                api_token=os.environ.get("GROOT_API_TOKEN"),
            )
            if not policy.ping():
                detail = f" ({policy.last_error})" if policy.last_error else ""
                if args.fallback == "vision" and not args.check_only:
                    print(
                        f"WARNING: GR00T server at {args.groot_server} did not answer{detail}; "
                        "starting directly in Vision-IK fallback mode."
                    )
                    policy.close()
                    policy = None
                else:
                    ssh_hint = "groot-h100x2" if args.vla_mode == "droid" else "groot-inference"
                    sys.exit(
                        f"GR00T server at {args.groot_server} did not answer{detail}: "
                        f"check SSH tunnel (ssh -F ~/.brev/ssh_config -N -L {port}:127.0.0.1:{port} {ssh_hint}) "
                        f"and GROOT_API_TOKEN"
                    )
        if args.check_only:
            return run_check_only(cell, arm, stations, box, policy, need, args)

        if args.picker == "auto" and args.fallback == "vision" and args.observe_camera == "cam1":
            print(
                "WARNING: --observe-camera cam1 counts pieces from the wrist camera and does not produce "
                "table-frame piece coordinates; Vision-IK fallback requires --observe-camera cam2."
            )

        stop = threading.Event()
        log = EventLog(run_dir)
        try:
            vision_picker = VisionIKPicker(
                arm,
                grasp_z=args.vision_grasp_z,
                on_event=lambda kind, **d: log.event(kind, **d),
            )
            if args.picker == "vision":
                picker: PickPolicy = vision_picker
            elif wants_groot:
                if policy is None:
                    vla_picker = None
                elif args.vla_mode == "droid":
                    vla_picker = DroidGrootPicker(
                        arm,
                        policy,
                        execution_horizon=args.execution_horizon,
                        max_steps=args.max_pick_steps,
                        close_threshold=args.close_threshold,
                        on_step=lambda **d: log.event("vla_step", **d),
                    )
                else:
                    vla_picker = GrootPicker(
                        arm,
                        policy,
                        execution_horizon=args.execution_horizon,
                        max_steps=args.max_pick_steps,
                        close_threshold=args.close_threshold,
                        on_step=lambda **d: log.event("vla_step", **d),
                    )
                if args.fallback == "vision":
                    picker = FallbackPicker(
                        arm,
                        vla_picker,
                        vision_picker,
                        sticky_after=args.vla_fallback_after,
                        primary_name=f"groot-{args.vla_mode}",
                        on_fallback=lambda **d: log.event("picker_fallback", **d),
                    )
                else:
                    assert vla_picker is not None
                    picker = vla_picker
            else:
                picker = ScriptedPicker(arm)
            if args.inspector == "atlas":
                from atlas_inspector import AtlasInspector
                inspector: Inspector = AtlasInspector(cell, args.atlas_root, run_dir / "inspection")
            elif args.inspector == "http":
                inspector = HttpInspector(cell, args.inspector_url)
            else:
                inspector = NullInspector()

            scenes = None  # None: KittingRun's own bookkeeping (nominal boxes + tally)
            bin_detector = None
            if not args.sim and args.vision != "none":
                from scene_perception import CameraScene, WristCameraScene  # noqa: PLC0415

                p2t, p2t_source = _load_overhead_p2t(cell, args.homography_from_layout)
                cam2_scene = CameraScene(cell, stations, p2t) if p2t is not None else None
                if args.detect_bins:
                    if cam2_scene is None:
                        sys.exit(
                            "--detect-bins requires config/overhead_homography.json "
                            "(run scripts/calibrate_overhead.py, or pass --homography-from-layout)."
                        )
                    bin_detector = cam2_scene.detect_bins
                    print(f"STARTUP BIN DETECTION: enabled via cam2 ({p2t_source}).")
                if args.observe_camera == "cam1":
                    scenes = WristCameraScene(cell, stations)
                elif cam2_scene is not None:
                    scenes = cam2_scene
                elif args.vision == "camera":
                    sys.exit(
                        "--vision camera with --observe-camera cam2 requires config/overhead_homography.json "
                        "(or --homography-from-layout)."
                    )
                else:
                    print("NO VISION: using nominal box positions and our own piece tally (dry run only).")
            elif not args.sim:
                print("NO VISION: using nominal box positions and our own piece tally (dry run only).")

            cfg = RunConfig(
                time_limit_s=args.time_limit,
                max_resets=4,
                max_box_shift_m=0.12 if args.detect_bins else 0.06,
                require_inspect_pose=args.execute,
                detect_bins_at_start=args.detect_bins and not args.sim,
                observe_at_hover=(args.observe_camera == "cam1") and not args.sim,
                reset_on_error=not args.no_reset_on_error,
                recover_protective_stop=not args.no_reset_on_error,
                scramble_after_misses=2,
            )
            scrambler = (
                VisionScrambler(arm, log)
                if (not args.sim and not args.no_scramble and scenes is not None and args.observe_camera == "cam2")
                else None
            )
            if scrambler is not None:
                vision_picker.reject_blocked = True
            run = KittingRun(
                arm, picker, inspector, need, cfg, log, stop,
                scenes=scenes, bin_detector=bin_detector, scrambler=scrambler,
            )
            result = run.run()
        finally:
            log.close()
        print(json.dumps(result.__dict__, indent=1))
        return 0 if result.success else 1
    finally:
        if policy is not None:
            policy.close()


if __name__ == "__main__":
    raise SystemExit(main())
