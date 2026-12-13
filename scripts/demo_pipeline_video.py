#!/usr/bin/env python3
"""Closed-loop demo video of the FULL kitting pipeline with a perfect VLA and a perfect Qwen inspector.

The real pipeline code runs unchanged (kitting_pipeline.KittingRun: observe -> choose colour -> hover -> pick -> hover ->
check position -> drop at the box centre -> hover ...) on a virtual cell. Only three things are oracles:
  * the camera: reports the true box centres (jittered from nominal) and the true piece counts
  * the VLA:    picks a reachable piece of the asked colour (nearest to the crate centre) and lifts it, never misses
  * Qwen:       tells the true colour and whether the piece is defective (-> reject bin)
Motion is the real IK-verified path of every move, replayed with timing (move_j 0.5 rad/s, move_l 0.1 m/s).
The arm is drawn from the same forward kinematics as the planner (UR3 DH). Nothing here touches a robot.

  uv run --with numpy --with matplotlib --with imageio-ffmpeg python scripts/demo_pipeline_video.py \
      --instruction "3 blue, 1 black, 1 beige" --out runs/demo/pipeline_demo.mp4
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kitting_pipeline as kp  # noqa: E402
import ur_ik as ik  # noqa: E402
import ur_kinematics as kin  # noqa: E402
from fake_cell import FakeCell  # noqa: E402
from scene_perception import Scene  # noqa: E402

HOME = (-1.4977582136737269, -1.6436947027789515, -1.190376106892721, -1.8033879438983362, 1.577185034751892, -0.07400256792177373)
COL = {"blue": "#2f6fe0", "black": "#2b2b2b", "beige": "#d9c9a0"}
FIX_YAW_BIN = 0.0


# ----------------------------------------------------------------------------- world (oracle)
@dataclass
class Piece:
    id: int
    color: str
    defective: bool
    xy: np.ndarray
    angle: float
    state: str = "pile"  # pile | held | kit | reject | source
    t_pick: float = math.inf
    t_drop: float = math.inf
    rest_xy: np.ndarray | None = None


class World:
    def __init__(self, st: kp.Stations, seed: int = 3, defects=(("blue", 1), ("black", 1))) -> None:
        rng = np.random.default_rng(seed)
        jit = lambda xy: np.asarray(xy) + rng.uniform(-0.012, 0.012, 2)  # noqa: E731 - the boxes are not exactly where nominal says
        self.crate, self.kit, self.reject = jit(st.source_xy), jit(st.kit_xy), jit(st.reject_xy)
        self.st = st
        colors = ["blue"] * 10 + ["black"] * 8 + ["beige"] * 2
        pts: list[np.ndarray] = []
        while len(pts) < len(colors):
            p = self.crate + rng.uniform([-0.095, -0.145], [0.095, 0.145])
            if all(np.linalg.norm(p - q) > 0.04 for q in pts):
                pts.append(p)
        order = rng.permutation(len(colors))
        self.pieces = [Piece(i, colors[order[i]], False, pts[i], rng.uniform(0, math.pi)) for i in range(len(colors))]
        self.defects = defects
        self.held: Piece | None = None
        self.slots = {"kit": 0, "reject": 0}

    def pile(self):
        return [p for p in self.pieces if p.state == "pile"]

    def reachable(self, p: Piece, arm: kp.Arm) -> bool:
        try:
            for z in (self.st.hover_z, 0.03):
                ik.solve(ik.tool_down_T([*p.xy, z], self.st.yaw), arm.offset, arm.q(), arm.jmin, arm.jmax)
            return True
        except ik.IKError:
            return False

    def pickable(self, color: str, arm: kp.Arm) -> Piece | None:
        """The VLA's choice: a piece of this colour it can reach, nearest the crate centre."""
        for p in sorted((p for p in self.pile() if p.color == color), key=lambda p: np.linalg.norm(p.xy - self.crate)):
            if self.reachable(p, arm):
                return p
        return None

    def mark_defects(self, arm: kp.Arm, defects) -> None:
        """The first pieces the VLA will meet of these colours are the defective ones (so the demo shows the reject path)."""
        for p in self.pieces:
            p.defective = False
        for color, n in defects:
            near = sorted((p for p in self.pieces if p.color == color and self.reachable(p, arm)), key=lambda p: np.linalg.norm(p.xy - self.crate))
            for p in near[:n]:
                p.defective = True

    def release(self, xy, t: float) -> None:
        p = self.held
        if p is None:
            return
        self.held = None
        p.t_drop = t
        for name, centre, half in (("kit", self.kit, (0.049, 0.076)), ("reject", self.reject, (0.045, 0.049))):
            if np.all(np.abs(np.asarray(xy) - centre) <= np.asarray(half) + 0.02):
                k = self.slots[name]
                self.slots[name] += 1
                cols = 2
                p.state, p.rest_xy = name, centre + np.array([(k % cols - 0.5) * 0.04, (k // cols - 1.0) * 0.032])
                return
        if np.all(np.abs(np.asarray(xy) - self.crate) <= (0.118, 0.168)):
            p.state, p.rest_xy = "pile", np.asarray(xy, float)
            p.t_pick = math.inf
            return
        p.state, p.rest_xy = "floor", np.asarray(xy, float)


# ----------------------------------------------------------------------------- recorder (virtual clock + replayable trajectory)
@dataclass
class Segment:
    t0: float
    t1: float
    path: list
    label: str


@dataclass
class Recorder:
    t: float = 0.0
    segments: list = field(default_factory=list)
    drags: list = field(default_factory=list)
    phases: list = field(default_factory=list)  # (t, phase, info)
    notes: list = field(default_factory=list)  # (t, text)
    last_counts: list = field(default_factory=list)  # (t, Counter) from the camera
    phase: str = "idle"

    def clock(self) -> float:
        return self.t

    def add(self, path, dur: float, label: str = "") -> None:
        self.segments.append(Segment(self.t, self.t + dur, [np.asarray(q, float) for q in path], label))
        self.t += dur


class DemoLog(kp.EventLog):
    def __init__(self, rec: Recorder) -> None:
        super().__init__(None, clock=rec.clock, echo=False)
        self.rec = rec

    def status(self, **data) -> None:
        self.rec.phase = data.get("phase", self.rec.phase)
        self.rec.phases.append((self.rec.t, data.get("phase"), {k: v for k, v in data.items() if k != "phase"}))

    def event(self, kind: str, **data) -> None:
        r = self.rec
        txt = {
            "observe": lambda: "camera: box centres + pieces " + " ".join(f"{k}:{v}" for k, v in (data.get("counts") or {}).items()),
            "choose": lambda: f"ask VLA for {data.get('color').upper()} ({data.get('why').split(' (')[0]})",
            "pick": lambda: f"VLA grasp {'OK' if data.get('ok') else 'FAILED'}",
            "inspect": lambda: (f"Qwen: {data['color']} {'DEFECTIVE' if data['defective'] else 'good'} -> {data['decision'].upper()}"),
            "placed": lambda: f"dropped in {data.get('where')} ({data.get('color')})",
            "end": lambda: f"END: {data.get('reason')}",
            "check_pose": lambda: "check from here",
        }.get(kind)
        if txt:
            r.notes.append((r.t, txt()))
            if kind == "observe":
                r.last_counts.append((r.t, Counter(data.get("counts") or {})))


class RecCell(FakeCell):
    def __init__(self, *a, rec: Recorder, world: World, **k) -> None:
        super().__init__(*a, **k)
        self.rec, self.world = rec, world

    def move_j(self, joints, speed: float = 0.0, acceleration: float = 0.0) -> str:
        q0 = self.q.copy()
        super().move_j(joints)
        d = float(np.max(np.abs(self.q - q0)))
        n = max(2, math.ceil(d / 0.03))
        self.rec.add([q0 + (self.q - q0) * i / n for i in range(n + 1)], d / (speed or 0.5) + 0.25, "move_j")
        return "done"

    def move_l(self, pose, speed: float = 0.0, acceleration: float = 0.0) -> str:
        q0 = self.q.copy()
        path = ik.plan_line(q0, kin.pose_to_T(pose), self.offset)
        self.q = path[-1].copy()
        dist = float(np.linalg.norm(kin.tcp(path[-1], self.offset)[:3, 3] - kin.tcp(q0, self.offset)[:3, 3]))
        self.rec.add(path, max(0.4, dist / (speed or 0.1)) + 0.15, "move_l")
        return "done"

    def gripper_close(self) -> str:
        r = super().gripper_close()
        self.rec.add([self.q], 0.8, "grip close")
        return r

    def gripper_open(self) -> str:
        held = self.holding
        r = super().gripper_open()
        self.rec.add([self.q], 0.8, "grip open")
        if held:
            self.world.release(kin.tcp(self.q, self.offset)[:2, 3], self.rec.t)
        return r


class OraclePicker:
    """A perfect VLA: finds a reachable piece of the colour, goes down on it, grips, lifts."""

    def __init__(self, arm: kp.Arm, world: World, rec: Recorder) -> None:
        self.arm, self.world, self.rec = arm, world, rec

    def pick(self, color: str) -> kp.PickResult:
        st, a = self.arm.st, self.arm
        p = self.world.pickable(color, a)
        if p is None:
            return kp.PickResult(False, "no reachable piece of that colour")
        a.line_to((*p.xy, st.hover_z), what="vla: over the piece")
        a.line_to((*p.xy, 0.03), what="vla: descend")
        a.gripper_close()
        p.state, p.t_pick = "held", self.rec.t
        self.world.held = p
        a.line_to((*p.xy, st.hover_z), what="vla: lift")
        return kp.PickResult(True, "oracle", 0)


class OracleScenes:
    def __init__(self, world: World, rec: Recorder) -> None:
        self.w, self.rec = world, rec

    def observe(self) -> Scene:
        return Scene(tuple(self.w.crate), tuple(self.w.kit), tuple(self.w.reject), Counter(p.color for p in self.w.pile()), [], True)


class OracleInspector:
    def __init__(self, world: World, run_ref: list) -> None:
        self.w, self.run_ref = world, run_ref

    def inspect(self, expected: str, needed: list[str]) -> kp.Verdict:
        p = self.w.held
        if p.defective:
            return kp.Verdict(p.color, True, 0.97, "reject", "missing clamp screw")
        return kp.Verdict(p.color, False, 0.97, "kit" if p.color in needed else "return_to_source", "intact")


# ----------------------------------------------------------------------------- run
def demo_stations(check_xyz=None):
    """Keep the virtual bin layout while sharing the pipeline's inspection TCP."""
    if check_xyz is not None:
        return kp.Stations(home_joints=HOME, inspect_xyz=tuple(check_xyz))
    configured = kp.Stations.load()
    return kp.Stations(home_joints=HOME, inspect_xyz=configured.inspect_xyz,
                       inspect_quat=configured.inspect_quat, inspect_yaw=configured.inspect_yaw)


def run_demo(instruction: str, seed: int, check_xyz=None):
    st = demo_stations(check_xyz)
    world = World(st, seed)
    rec = Recorder()
    cell = RecCell(HOME, crate_xy=world.crate, rec=rec, world=world)
    arm = kp.Arm(cell, st, kp.SafetyLimits())
    world.mark_defects(arm, world.defects)
    log = DemoLog(rec)
    need = kp.parse_instruction(instruction)
    run = kp.KittingRun(arm, OraclePicker(arm, world, rec), OracleInspector(world, []), need, kp.RunConfig(time_limit_s=1e9), log,
                        clock=rec.clock, scenes=OracleScenes(world, rec))
    res = run.run()
    rec.add([cell.q], 2.5, "end")
    return st, world, rec, res, need


# ----------------------------------------------------------------------------- drawing
def arm_points(q):
    T, pts = np.eye(4), [np.zeros(3)]
    for i in range(6):
        T = T @ kin._dh(q[i], kin.D[i], kin.A[i], kin.ALPHA[i])
        pts.append(T[:3, 3].copy())
    tip = (T @ np.array([0, 0, 0.1773, 1.0]))[:3]
    return np.array(pts), tip


def q_at(rec: Recorder, t: float):
    for s in rec.segments:
        if t <= s.t1 or s is rec.segments[-1]:
            f = 0.0 if s.t1 <= s.t0 else min(1.0, max(0.0, (t - s.t0) / (s.t1 - s.t0)))
            x = f * (len(s.path) - 1)
            i = min(int(x), len(s.path) - 1)
            j = min(i + 1, len(s.path) - 1)
            return s.path[i] + (s.path[j] - s.path[i]) * (x - i), s
    return rec.segments[-1].path[-1], rec.segments[-1]


def render(st, world, rec, res, need, out: Path, fps: int, speed: float, instruction: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.patches import Polygon, Rectangle

    try:
        import imageio_ffmpeg

        matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#f4f5f7")
    ax = fig.add_axes([0.03, 0.06, 0.52, 0.88])
    side = fig.add_axes([0.58, 0.07, 0.40, 0.27])
    info = fig.add_axes([0.58, 0.40, 0.40, 0.55])
    info.axis("off")

    def boxes(a, side_view: bool):
        for name, c, inner, top, colr in (("grey box", world.crate, (0.236, 0.336), st.source_top_z, "#9a9da3"),
                                          ("kit", world.kit, (0.097, 0.152), st.kit_top_z, "#58b06a"),
                                          ("reject", world.reject, (0.09, 0.098), st.reject_top_z, "#5f87d6")):
            if side_view:
                a.add_patch(Rectangle((c[0] - inner[0] / 2, 0), inner[0], top, fc=colr, ec="k", alpha=0.55))
            else:
                a.add_patch(Rectangle((c[0] - inner[0] / 2, c[1] - inner[1] / 2), inner[0], inner[1], fc=colr, ec="k", alpha=0.45, lw=1.5))
                a.text(c[0], c[1] + inner[1] / 2 + 0.012, name, ha="center", fontsize=9, color="#333")

    ax.set_xlim(-0.12, 0.62)
    ax.set_ylim(-0.50, 0.12)
    ax.set_aspect("equal")
    ax.set_title("top view (robot base frame, m)", fontsize=10)
    ax.grid(alpha=0.25)
    boxes(ax, False)
    ax.plot([0], [0], "ks", ms=14)
    side.set_xlim(-0.12, 0.62)
    side.set_ylim(-0.02, 0.56)
    side.set_aspect("equal")
    side.set_title("side view (x-z)", fontsize=9)
    side.grid(alpha=0.25)
    boxes(side, True)
    side.axhline(st.hover_z, ls="--", c="#888", lw=0.8)
    side.text(0.61, st.hover_z + 0.005, "hover 0.182", ha="right", fontsize=7, color="#666")
    side.axhline(st.travel_z, ls=":", c="#aaa", lw=0.8)
    if st.inspect_xyz is not None:
        for a_, y_ in ((ax, st.inspect_xyz[1]), (side, st.inspect_xyz[2])):
            a_.plot([st.inspect_xyz[0]], [y_], marker="x", c="#8a2be2", ms=10, mew=2.5, zorder=4)
        ax.text(st.inspect_xyz[0] + 0.015, st.inspect_xyz[1], "check", fontsize=8, color="#8a2be2")
    (arm_top,) = ax.plot([], [], "-o", c="#d4531f", lw=7, ms=8, solid_capstyle="round", zorder=5)
    (tip_top,) = ax.plot([], [], "o", c="k", ms=6, zorder=6)
    (arm_side,) = side.plot([], [], "-o", c="#d4531f", lw=4, ms=5, zorder=5)
    (tip_side,) = side.plot([], [], "o", c="k", ms=4, zorder=6)
    patches = {}
    for p in world.pieces:
        poly = Polygon(np.zeros((4, 2)), closed=True, fc=COL[p.color], ec="#ffffff" if p.color == "black" else "#222", lw=1, zorder=3)
        ax.add_patch(poly)
        patches[p.id] = poly
    wr, hr = 0.034, 0.022

    def corners(xy, ang):
        c, s = math.cos(ang), math.sin(ang)
        R = np.array([[c, -s], [s, c]])
        return np.array([xy + R @ np.array(d) for d in ((-wr / 2, -hr / 2), (wr / 2, -hr / 2), (wr / 2, hr / 2), (-wr / 2, hr / 2))])

    total_t = rec.t
    n_frames = int(total_t / speed * fps) + 1
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = FFMpegWriter(fps=fps, bitrate=3500)
    with writer.saving(fig, str(out), dpi=100):
        for fi in range(n_frames):
            t = min(total_t, fi * speed / fps)
            q, seg = q_at(rec, t)
            pts, tip = arm_points(q)
            chain = np.vstack([pts, tip])
            arm_top.set_data(chain[:, 0], chain[:, 1])
            arm_side.set_data(chain[:, 0], chain[:, 2])
            tip_top.set_data([tip[0]], [tip[1]])
            tip_side.set_data([tip[0]], [tip[2]])
            for p in world.pieces:
                if t < p.t_pick or p.state == "pile" and p.t_pick == math.inf:
                    pos, vis, ang = p.xy, True, p.angle
                elif t < p.t_drop:
                    pos, vis, ang = tip[:2], True, p.angle
                else:
                    pos, vis, ang = (p.rest_xy if p.rest_xy is not None else p.xy), True, 0.0 if p.state in ("kit", "reject") else p.angle
                patches[p.id].set_xy(corners(np.asarray(pos), ang))
                patches[p.id].set_visible(vis)
                held = p.t_pick <= t < p.t_drop
                patches[p.id].set_zorder(7 if held else 3)
                flag = p.defective and ((p.state == "reject" and t >= p.t_drop) or (held and rec_phase(rec, t) == "place_reject"))
                patches[p.id].set_edgecolor("#e02020" if flag else ("#ffffff" if p.color == "black" else "#222222"))
                patches[p.id].set_linewidth(3 if flag else 1)
            info.clear()
            info.axis("off")
            phase, pinfo = phase_at(rec, t)
            kit_n = kit_counts_at(world, t)
            info.text(0, 1.0, f"Recipe: {instruction}", fontsize=15, weight="bold", va="top")
            y = 0.88
            for c in kp.COLORS:
                have, want = kit_n.get(c, 0), need.get(c, 0)
                info.text(0.0, y, f"{c:<6}", fontsize=13, va="top", color=COL[c] if c != "beige" else "#a89560", weight="bold")
                info.text(0.17, y, "●" * have + "○" * max(0, want - have), fontsize=15, va="top", color=COL[c] if c != "beige" else "#b9a574")
                info.text(0.55, y, f"{have}/{want}", fontsize=13, va="top")
                y -= 0.085
            rej = sum(1 for p in world.pieces if p.state == "reject" and p.t_drop <= t)
            info.text(0.0, y, f"rejected (defective): {rej}", fontsize=12, va="top", color="#c02020")
            y -= 0.11
            info.text(0.0, y, f"PHASE  {phase.upper()}", fontsize=16, va="top", weight="bold", color="#1c4fa8")
            y -= 0.095
            seen = latest(rec.last_counts, t)
            if seen is not None:
                info.text(0.0, y, f"camera sees in grey box: {dict(seen)}", fontsize=10, va="top", color="#444")
            y -= 0.075
            for (nt, txt) in [n for n in rec.notes if n[0] <= t][-5:][::-1]:
                info.text(0.0, y, f"{nt:5.0f}s {txt}"[:66], fontsize=9.5, va="top", family="monospace", color="#222")
                y -= 0.065
            info.text(1.0, 1.0, f"t = {t:6.1f} s  (x{speed:g})", fontsize=11, ha="right", va="top", color="#555")
            writer.grab_frame()
    return n_frames


def rec_phase(rec, t):
    return phase_at(rec, t)[0]


def phase_at(rec, t):
    cur = ("idle", {})
    for (pt, ph, info) in rec.phases:
        if pt <= t:
            cur = (ph or cur[0], info)
        else:
            break
    return cur


def latest(items, t):
    out = None
    for (it, v) in items:
        if it <= t:
            out = v
    return out


def kit_counts_at(world, t):
    return Counter(p.color for p in world.pieces if p.state == "kit" and p.t_drop <= t)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--instruction", default="3 blue, 1 black, 1 beige")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "runs" / "demo" / "pipeline_demo.mp4"))
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--speed", type=float, default=4.0, help="playback speed vs the real-time motion")
    ap.add_argument("--check-xyz", type=float, nargs=3, metavar=("X", "Y", "Z"),
                    help="override the configured inspection TCP with a tool-down XYZ in the base frame")
    args = ap.parse_args()
    st, world, rec, res, need = run_demo(args.instruction, args.seed, args.check_xyz)
    print(f"pipeline result: success={res.success} reason={res.reason!r} kit={res.kit} rejected={res.rejected} picks={res.picks}"
          f" virtual time {rec.t:.0f}s")
    n = render(st, world, rec, res, need, Path(args.out), args.fps, args.speed, args.instruction)
    print(f"wrote {args.out}: {n} frames, {n / args.fps:.0f}s")
    return 0 if res.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
