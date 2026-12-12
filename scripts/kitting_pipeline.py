#!/usr/bin/env python3
"""Outer shell of the kitting pipeline: instruction -> repeated (pick -> inspect -> place) until the kit is right.

    "2 blue, 2 black, 1 beige"
        -> for each block still needed:  go above the source crate
                                         PICK     the learned policy (GR00T) grips a block of that colour and lifts it
                                         CHECK    the gripper really holds something, else retry
                                         INSPECT  Qwen inspector: colour + defect -> kit | reject | return_to_source
                                         PLACE    IK-planned, safety-checked transfer to the kit / reject bin / back
        -> stop when the kit has the five blocks, the clock runs out, or a stop is requested.

Pieces (each one a plain class you can swap or test alone):
  Stations      where things are (source crate, kit bin, reject bin, heights). From config/sim_layout.json, overridden by
                config/stations.json (taught on the real cell: see docs/pipeline.md). Heights are NOT measured yet.
  Arm           the one place that moves the robot. The cell's move_l / move_j do the motion; ur_ik is only used to
                verify each path (workspace box, table height, joint limits, no branch flip) BEFORE the command is sent.
  PickPolicy    GrootPicker (closed loop, the learned policy) or ScriptedPicker (open loop, for tests and fallback).
  Inspector     HttpInspector (scripts/defect_inspector_*.py service) or NullInspector.
  KittingRun    the state machine, with an event log (runs/<ts>/events.jsonl) and a status.json the UI can poll.

Run:
  python scripts/kitting_pipeline.py --sim --instruction "2 blue, 2 black, 1 beige"      # pure simulation, no network
  python scripts/kitting_pipeline.py --instruction "..." --picker groot --inspector http   # DRY RUN on the live cell:
                                                    reads state/cameras, calls the policy, moves NOTHING
  python scripts/kitting_pipeline.py ... --execute                                      # moves the arm (see below)

SAFETY (CLAUDE.md applies): --execute needs config/workspace_box.json (or --box) and "someone at the emergency stop"
confirmed at the prompt; Ctrl-C calls cell.stop(); an IK or safety failure aborts the run instead of improvising.
Teleop or touching a part during a run disqualifies that run: this script never asks for human input once started.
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
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ur_ik as ik  # noqa: E402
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
    for num, color in re.findall(r"(\d+|one|two|three|four|five|an?)\s+(blue|black|beige)", text.lower()):
        need[color] += int(num) if num.isdigit() else _WORDS[num]
    if not need:
        raise ValueError(f"no '<count> <colour>' found in {text!r}; colours are {', '.join(COLORS)}")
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
    inspect_joints: tuple[float, ...] | None = None  # optional taught pose that shows the held block to a camera
    home_joints: tuple[float, ...] | None = None  # default: MotionPrimitives' taught home
    calibrated: bool = False  # True once config/stations.json has measured values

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
            )
        except (OSError, KeyError, ValueError):
            pass
        if Path(taught).exists():
            data = json.loads(Path(taught).read_text())
            data.pop("_note", None)
            for key in ("source_xy", "kit_xy", "reject_xy", "inspect_joints", "home_joints"):
                if data.get(key) is not None:
                    data[key] = tuple(data[key])
            for key, value in data.items():
                if not hasattr(st, key):
                    raise ValueError(f"{taught}: unknown key {key!r}")
                setattr(st, key, value)
            st.calibrated = True
        return st


# ============================================================================= arm
@dataclass
class SafetyLimits:
    box_min: np.ndarray | None = None  # workspace box (config/workspace_box.json), tool tip, base frame
    box_max: np.ndarray | None = None
    min_tool_z: float = 0.012
    joint_move_speed: float = 0.5  # rad/s for move_j transfers
    line_speed: float = 0.10  # m/s for move_l paths


class Arm:
    """Moves the robot. Everything goes through `_check`, so no command is sent for a path that was not verified."""

    def __init__(self, cell, stations: Stations, limits: SafetyLimits, prim=None, now=time.monotonic, sleep=time.sleep) -> None:
        self.cell, self.st, self.lim, self.prim = cell, stations, limits, prim
        self.now, self.sleep = now, sleep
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
        for p in pts:
            if p[2] < self.lim.min_tool_z - 1e-4:
                raise SafetyError(f"{what}: tool z {p[2]:.3f} m is below the minimum {self.lim.min_tool_z:.3f} m")
            if self.lim.box_min is not None and (np.any(p < self.lim.box_min - 1e-3) or np.any(p > self.lim.box_max + 1e-3)):
                raise SafetyError(f"{what}: tool at {np.round(p, 3).tolist()} leaves the workspace box")

    def check_path(self, path, what: str) -> None:
        arr = np.asarray(path)
        if np.any(arr < self.jmin + 0.01) or np.any(arr > self.jmax - 0.01):
            raise SafetyError(f"{what}: a joint leaves its limits")
        self.check_points(ik.sample_path_cartesian(path, self.offset), what)

    # -- Cartesian line: IK verifies the whole straight path first, then the cell's own move_l runs it
    def line_to(self, xyz, yaw: float | None = None, what: str = "line", speed: float | None = None) -> None:
        yaw = self.st.yaw if yaw is None else yaw
        goal = ik.tool_down_T(xyz, yaw)
        path = ik.plan_line(self.q(), goal, self.offset, self.jmin, self.jmax)  # raises IKError: unreachable / branch flip
        self.check_path(path, what)  # raises SafetyError: box, table, joint limits
        self.cell.move_l(ik.T_to_pose(goal), speed=speed or self.lim.line_speed)

    def preflight(self) -> list[str]:
        """Every pose the run will visit, checked for reachability (tool down, fixed heading) from the current arm
        pose. Returns the problems found (empty = fine), before anything moves."""
        st, q0, problems = self.st, self.q(), []
        for name, xy, top in (("source", st.source_xy, st.source_top_z), ("kit", st.kit_xy, st.kit_top_z), ("reject", st.reject_xy, st.reject_top_z)):
            for what, z in (("start/travel", st.travel_z), ("start", st.start_z), ("release", top + st.release_clearance_m)):
                p = np.array([*xy, z])
                try:
                    q = ik.solve(ik.tool_down_T(p, st.yaw), self.offset, q0, self.jmin, self.jmax)
                    self.check_points(ik.sample_path_cartesian([q], self.offset), f"{name} {what}")
                except (ik.IKError, SafetyError) as exc:
                    problems.append(f"{name} {what} z={z:.3f}: {exc}")
        return problems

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
        self.check_path(path, what)  # the joint-space arc is sampled too, not only its end
        self.cell.move_j(q1.tolist(), speed=self.lim.joint_move_speed)

    def home(self) -> None:
        if self.prim is not None:
            q1 = np.array(self.prim._poses["home"])
        elif self.st.home_joints is not None:
            q1 = np.array(self.st.home_joints)
        else:
            raise SafetyError("no home pose: pass MotionPrimitives or Stations.home_joints")
        self.joint_to(q1, "home")

    # -- gripper
    def gripper_open(self) -> None:
        self.cell.gripper_open()

    def gripper_close(self) -> dict:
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


class PickPolicy(Protocol):
    def pick(self, color: str) -> PickResult: ...


class Inspector(Protocol):
    def inspect(self, expected_color: str, needed: list[str]) -> Verdict: ...


class ScriptedPicker:
    """Open-loop pick at the crate centre: down, close, up. For tests, dry runs and as a debugging fallback."""

    def __init__(self, arm: Arm, grasp_z: float = 0.03, lift_z: float | None = None) -> None:
        self.arm, self.grasp_z, self.lift_z = arm, grasp_z, lift_z

    def pick(self, color: str) -> PickResult:
        st = self.arm.st
        self.arm.gripper_open()
        self.arm.line_to((*st.source_xy, self.grasp_z), what="pick: descend")
        g = self.arm.gripper_close()
        self.arm.line_to((*st.source_xy, self.lift_z or st.start_z), what="pick: lift")
        return PickResult(bool(g.get("grip_detected")), "scripted pick", 0)


class GrootPicker:
    """Closed-loop pick with the GR00T policy server (scripts/groot_policy_client.py does the same for a lone task).

    Reads both cameras + joints + gripper, asks the server for a 16-step chunk, runs the first `execution_horizon`
    steps through the clamped servo (to_servo: joint limits, speed, lead, workspace box), closes the gripper when
    the policy says so, and stops once the block is lifted (closed and the tool back above `lift_z`).
    """

    PROMPT = "pick a {color} terminal block and lift it"

    def __init__(self, arm: Arm, policy, hz: float = 15.0, execution_horizon: int = 8, max_steps: int = 160,
                 lift_margin_m: float = 0.03, now=time.monotonic, sleep=time.sleep, helpers=None) -> None:
        self.arm, self.policy, self.hz, self.K = arm, policy, hz, execution_horizon
        self.max_steps, self.lift_margin = max_steps, lift_margin_m
        self.now, self.sleep = now, sleep
        self.h = helpers  # groot_policy_client module (or a stand-in), imported lazily so tests need no pyzmq

    def _helpers(self):
        if self.h is None:
            import groot_policy_client as h  # noqa: PLC0415

            self.h = h
        return self.h

    def pick(self, color: str) -> PickResult:
        h, arm, cell = self._helpers(), self.arm, self.arm.cell
        box = None if arm.lim.box_min is None else (arm.lim.box_min, arm.lim.box_max)
        dt, task = 1.0 / self.hz, self.PROMPT.format(color=color)
        arm.gripper_open()
        step, grip_cmd, closed_at_z = 0, 0.0, None
        cell.servo_start()
        try:
            while step < self.max_steps:
                t0 = self.now()
                q = arm.q()
                grip = h.gripper_01(cell)
                action, _ = self.policy.get_action(h.build_obs(cell, q, grip, task))
                chunk = np.asarray(action["arm"])[0]
                gr = np.asarray(action["gripper"])[0, :, 0]
                if step == 0 and np.max(np.abs(chunk[0] - q)) > h.MAX_FIRST_STEP_RAD:
                    return PickResult(False, "policy's first action is far from the arm (out-of-distribution scene?)", step)
                try:
                    times, pts = h.to_servo(q, chunk[: self.K], dt, arm.jmin, arm.jmax, box, arm.offset)
                except RuntimeError as exc:
                    raise SafetyError(str(exc)) from exc
                arm.check_points(ik.sample_path_cartesian([np.array(p) for p in pts], arm.offset), "policy path")
                cell.servo(times, pts)
                want = float(gr[min(self.K - 1, len(gr) - 1)])
                if want > 0.6 and grip_cmd < 0.5:
                    cell.servo_stop()  # gripper commands are refused while servoing? stop, grip, resume
                    arm.gripper_close()
                    cell.servo_start()
                    grip_cmd, closed_at_z = 1.0, float(arm.tcp_xyz()[2])
                self.sleep(max(0.0, self.K * dt - (self.now() - t0)))
                step += self.K
                if closed_at_z is not None and float(arm.tcp_xyz()[2]) >= closed_at_z + self.lift_margin:
                    break
        finally:
            cell.servo_stop()
        if closed_at_z is None:
            return PickResult(False, "policy never closed the gripper", step)
        held = bool(cell.gripper_state().get("grip_detected"))
        return PickResult(held, "" if held else "gripper closed on nothing", step)


class NullInspector:
    """No defect check: every block is what was asked for and good. Only for dry runs / tests."""

    def inspect(self, expected_color: str, needed: list[str]) -> Verdict:
        return Verdict(expected_color, False, 1.0, "kit" if expected_color in needed else "return_to_source", "no inspection")


class HttpInspector:
    """The Qwen inspection service (docs/defect-inspection.md). Fails safe: any error -> reject (a good block in the
    reject bin is only noted by the judges, a bad block in the kit fails the try)."""

    def __init__(self, cell, url: str = "http://127.0.0.1:8090", cameras=("cam1", "cam2"), timeout_s: float = 60.0) -> None:
        self.cell, self.url, self.cameras, self.timeout_s = cell, url, cameras, timeout_s

    def inspect(self, expected_color: str, needed: list[str]) -> Verdict:
        try:
            import defect_inspector_client as dic  # noqa: PLC0415

            frames = [(cam, bytes(self.cell.image(cam))) for cam in self.cameras]
            r = dic.inspect_images(self.url, frames, needed_colors=needed, expected_color=expected_color, timeout_s=self.timeout_s)
            return Verdict(str(r["color"]), bool(r["is_defective"]), float(r["confidence"]), str(r["decision"]), str(r.get("reason", "")))
        except Exception as exc:  # noqa: BLE001 - the inspector must never crash a run
            return Verdict("unknown", True, 0.0, "reject", f"inspector failed ({type(exc).__name__}: {exc}); rejecting to be safe")


# ============================================================================= run
class Phase(str, Enum):
    IDLE = "idle"
    TO_SOURCE = "to_source"
    PICK = "pick"
    INSPECT = "inspect"
    PLACE_KIT = "place_kit"
    PLACE_REJECT = "place_reject"
    RETURN_SOURCE = "return_source"
    DONE = "done"
    FAILED = "failed"
    STOPPED = "stopped"


@dataclass
class RunConfig:
    time_limit_s: float = 600.0  # the demo is 10 minutes
    max_picks: int = 24
    max_consecutive_misses: int = 3


@dataclass
class RunResult:
    success: bool
    reason: str
    kit: dict[str, int]
    rejected: dict[str, int]
    picks: int
    elapsed_s: float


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


class KittingRun:
    def __init__(self, arm: Arm, picker: PickPolicy, inspector: Inspector, need: dict[str, int], cfg: RunConfig | None = None,
                 log: EventLog | None = None, stop: threading.Event | None = None, clock=time.monotonic) -> None:
        self.arm, self.picker, self.inspector = arm, picker, inspector
        self.cfg, self.log, self.stop, self.clock = cfg or RunConfig(), log or EventLog(None), stop or threading.Event(), clock
        self.need = Counter(need)
        self.remaining = Counter(need)
        self.kit: Counter = Counter()
        self.rejected: Counter = Counter()
        self.stock = Counter(STOCK)  # blocks still in the source bin, by colour
        self.picks = 0
        self.phase = Phase.IDLE
        self.t0 = clock()

    # -- helpers
    def _set(self, phase: Phase, **info) -> None:
        self.phase = phase
        self.log.status(phase=phase.value, need=dict(self.need), kit=dict(self.kit), rejected=dict(self.rejected),
                        picks=self.picks, elapsed_s=round(self.clock() - self.t0, 1), **info)

    def next_color(self) -> str | None:
        """Scarcest needed colour first (only 2 beige in the bin), skipping colours the bin has run out of."""
        options = [c for c, n in self.remaining.items() if n > 0 and self.stock[c] > 0]
        return min(options, key=lambda c: (self.stock[c], c)) if options else None

    def _above_source(self) -> None:
        st = self.arm.st
        self._set(Phase.TO_SOURCE)
        z_now = float(self.arm.tcp_xyz()[2])
        if z_now < st.start_z - 0.02:  # never swing sideways low: rise first
            self.arm.line_to((*self.arm.tcp_xyz()[:2], st.travel_z), what="rise")
        self.arm.joint_to_pose((*st.source_xy, st.start_z), what="to source")

    def _carry_to(self, xy, top_z: float, what: str) -> None:
        st, arm = self.arm.st, self.arm
        arm.line_to((*arm.tcp_xyz()[:2], st.travel_z), what=f"{what}: rise")
        arm.joint_to_pose((*xy, st.travel_z), what=f"{what}: transfer")
        arm.line_to((*xy, top_z + st.release_clearance_m), what=f"{what}: descend")
        arm.gripper_open()
        arm.line_to((*xy, st.travel_z), what=f"{what}: retreat")

    # -- the loop
    def run(self) -> RunResult:
        cfg, misses = self.cfg, 0
        self.log.event("start", need=dict(self.need))
        try:
            self.arm.ready()
            problems = self.arm.preflight()
            if problems:
                raise SafetyError("preflight: " + "; ".join(problems))
            while sum(self.remaining.values()) > 0:
                if self.stop.is_set():
                    return self._end(Phase.STOPPED, False, "stop requested")
                if self.clock() - self.t0 > cfg.time_limit_s:
                    return self._end(Phase.FAILED, False, "time limit")
                if self.picks >= cfg.max_picks or misses >= cfg.max_consecutive_misses:
                    return self._end(Phase.FAILED, False, "too many failed picks" if misses else "pick limit")
                color = self.next_color()
                if color is None:
                    return self._end(Phase.FAILED, False, "the source bin cannot provide what is still needed")

                self._above_source()
                self._set(Phase.PICK, target=color)
                self.picks += 1
                res = self.picker.pick(color)
                self.log.event("pick", target=color, ok=res.ok, reason=res.reason, steps=res.steps)
                if not res.ok:
                    misses += 1
                    self.arm.gripper_open()
                    continue
                misses = 0

                needed = [c for c, n in self.remaining.items() if n > 0]
                self._set(Phase.INSPECT, target=color)
                if self.arm.st.inspect_joints is not None:
                    self.arm.joint_to(np.array(self.arm.st.inspect_joints), "to inspection pose")
                v = self.inspector.inspect(color, needed)
                self.log.event("inspect", target=color, color=v.color, defective=v.is_defective, conf=round(v.confidence, 2),
                               decision=v.decision, reason=v.reason)
                self._place(v, color)
            return self._end(Phase.DONE, True, "kit complete")
        except KeyboardInterrupt:
            self._emergency("Ctrl-C")
            return self._end(Phase.STOPPED, False, "interrupted")
        except SafetyError as exc:
            self._emergency(str(exc))
            return self._end(Phase.FAILED, False, f"safety: {exc}")
        except ik.IKError as exc:
            self._emergency(str(exc))
            return self._end(Phase.FAILED, False, f"ik: {exc}")

    def _place(self, v: Verdict, asked: str) -> None:
        st, color = self.arm.st, (v.color if v.color in COLORS else None)
        if v.decision == "kit" and color is not None and self.remaining[color] > 0 and not v.is_defective:
            self._set(Phase.PLACE_KIT, color=color)
            self._carry_to(st.kit_xy, st.kit_top_z, "kit")
            self.kit[color] += 1
            self.remaining[color] -= 1
            self.stock[color] -= 1
            self.log.event("placed", where="kit", color=color)
        elif v.decision == "return_to_source" and not v.is_defective and color is not None:
            self._set(Phase.RETURN_SOURCE, color=color)
            self._carry_to(st.source_xy, st.source_top_z, "return")
            self.log.event("placed", where="source", color=color)
        else:  # reject: defective, unknown, low confidence, or anything the rules above did not accept
            self._set(Phase.PLACE_REJECT, color=color or "unknown")
            self._carry_to(st.reject_xy, st.reject_top_z, "reject")
            self.rejected[color or "unknown"] += 1
            if color is not None:
                self.stock[color] -= 1
            self.log.event("placed", where="reject", color=color or "unknown")

    def _emergency(self, why: str) -> None:
        self.log.event("abort", why=why)
        try:
            self.arm.cell.stop()
        except Exception as exc:  # noqa: BLE001
            self.log.event("stop_failed", error=str(exc))

    def _end(self, phase: Phase, ok: bool, reason: str) -> RunResult:
        self._set(phase, reason=reason)
        res = RunResult(ok, reason, dict(self.kit), dict(self.rejected), self.picks, round(self.clock() - self.t0, 1))
        self.log.event("end", success=ok, reason=reason, kit=res.kit, rejected=res.rejected, picks=res.picks)
        return res


# ============================================================================= CLI
def load_box(arg) -> tuple[np.ndarray, np.ndarray] | None:
    if arg:
        return np.array(arg[:3]), np.array(arg[3:])
    f = REPO / "config" / "workspace_box.json"
    if f.exists():
        d = json.loads(f.read_text())
        return np.array(d["min"]), np.array(d["max"])
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--instruction", required=True, help='e.g. "2 blue, 2 black, 1 beige"')
    ap.add_argument("--sim", action="store_true", help="pure simulation: no network, scripted picker, null inspector")
    ap.add_argument("--execute", action="store_true", help="really move the arm (default: dry run on the live cell, nothing sent)")
    ap.add_argument("--picker", choices=("groot", "scripted"), default="groot")
    ap.add_argument("--inspector", choices=("http", "none"), default="http")
    ap.add_argument("--groot-server", default="127.0.0.1:5555")
    ap.add_argument("--inspector-url", default="http://127.0.0.1:8090")
    ap.add_argument("--host", default=os.environ.get("CELL_HOST", "192.168.252.40"))
    ap.add_argument("--box", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"))
    ap.add_argument("--time-limit", type=float, default=600.0)
    ap.add_argument("--run-dir", default=None, help="default runs/<timestamp>")
    args = ap.parse_args(argv)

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
            ap.error("set CELL_TOKEN")
        from cell_api import Cell  # noqa: PLC0415

        live = Cell(args.host, token, timeout_s=10.0)
        if args.execute:
            if box is None:
                sys.exit("no workspace box: run scripts/measure_workspace.py first (or --box). Refusing to move the arm.")
            if not stations.calibrated:
                sys.exit("config/stations.json is missing: the bin positions are still the sim twin's. Teach them first (docs/pipeline.md).")
            if input("Someone at the emergency stop and the area clear? Enter to start, anything else + Enter quits: ").strip():
                return 0
            cell = live
        else:
            from fake_cell import FakeCell  # noqa: PLC0415

            cell = FakeCell(live.state()["position"], real=live)
            print("DRY RUN: reads the live cell (state, cameras, policy); every motion is simulated, nothing is sent.")
        try:
            from scripts.motion_primitives import MotionPrimitives  # noqa: PLC0415

            prim = MotionPrimitives(cell)
        except ImportError:
            pass

    limits = SafetyLimits(None if box is None else box[0], None if box is None else box[1])
    arm = Arm(cell, stations, limits, prim)
    if args.picker == "groot":
        from groot_zmq_client import PolicyClient  # noqa: PLC0415

        host, port = args.groot_server.rsplit(":", 1)
        policy = PolicyClient(host=host, port=int(port), timeout_ms=5000, api_token=os.environ.get("GROOT_API_TOKEN"))
        if not policy.ping():
            sys.exit("GR00T server does not answer: is the SSH tunnel up (docs/inference.md)?")
        picker: PickPolicy = GrootPicker(arm, policy)
    else:
        picker = ScriptedPicker(arm)
    inspector: Inspector = HttpInspector(cell, args.inspector_url) if args.inspector == "http" else NullInspector()

    stop = threading.Event()
    log = EventLog(run_dir)
    run = KittingRun(arm, picker, inspector, need, RunConfig(time_limit_s=args.time_limit), log, stop)
    try:
        result = run.run()
    finally:
        log.close()
    print(json.dumps(result.__dict__, indent=1))
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
