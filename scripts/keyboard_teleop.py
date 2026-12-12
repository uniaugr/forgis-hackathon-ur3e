#!/usr/bin/env python3
"""Keyboard teleoperation of the UR3 through the cell's servo, with demonstration recording.

Cartesian control from the keyboard: each key press nudges a *target* tool pose; a damped-least-squares IK turns the
way to that target into a batch of timed joint targets, sent to the cell every 0.1 s (cell_api's servo: see
https://cell-api.readthedocs.io/en/latest/servo/). The cell has no keyboard device, so this runs on the laptop.

SAFETY (read CLAUDE.md): someone at the emergency stop, the area clear, small steps first.
  * The tool is kept inside the workspace box (config/workspace_box.json, see scripts/measure_workspace.py).
    Without a box the script refuses to move the arm (except with --dry-run).
  * The target never runs more than a few cm / degrees ahead of the arm, so releasing a key stops it within a moment.
  * If the script stops, crashes or loses the network, the cell's servo ends by itself within 1 s.
  * Space or Esc: hold where you are (the target is reset to the arm). Ctrl-C: stop the arm and quit.
  * --dry-run reads the real arm state but sends NOTHING: try the keys safely first.

    export CELL_HOST=192.168.252.40 CELL_TOKEN=...
    uv run python scripts/keyboard_teleop.py --dry-run
    uv run python scripts/keyboard_teleop.py --task "pick the blue block and put it in the kit bin"

Keys (the base's +x is "forward", away from the robot's base like on the gamepad: stand so +x points away from you):
  w / s   +x / -x          a / d   +y / -y          e / c   up / down  (or the arrow keys: up / down)
  [ / ]   turn the tool about the vertical (yaw)
  o / g   gripper open / grip
  + / -   bigger / smaller step         Tab   slow / fast speed
  r       start recording (needs --task)            1 / 2   stop and keep as success / failure      3  discard
  space / Esc  hold here                 h   help                 Q (shift-q)  quit
"""

from __future__ import annotations

import argparse
import json
import os
import select
import sys
import termios
import threading
import time
import tty
from pathlib import Path

import numpy as np
from cell_api import Cell, CellError

import ur_kinematics as kin

TICK_S = 0.1  # a new servo batch every 0.1 s
POINT_DT = 0.05  # spacing of the points in a batch
N_POINTS = 20  # a batch covers the next second
MAX_JOINT_SPEED = 0.35  # rad/s per joint (the cell allows 0.5)
MAX_LEAD_M = 0.03  # the target never more than 3 cm ahead of the arm...
MAX_LEAD_RAD = np.radians(15)  # ...nor 15 degrees
MAX_FOLLOW_ERR = 0.09  # rad: the arm lags the commands more than this -> stop (the cell refuses 0.1)
MIN_SIGMA = 0.02  # Jacobian's smallest singular value: below it the arm is near a singularity
SPEEDS = {"slow": (0.03, 0.15), "fast": (0.08, 0.40)}  # (m/s, rad/s)
STEPS = [0.002, 0.005, 0.01, 0.02]  # metres per key press
STEP_DEG_PER_M = 500.0  # yaw step in degrees = this * step (5 mm -> 2.5 deg)
BOX_FILE = Path(__file__).resolve().parent.parent / "config" / "workspace_box.json"
KEYS_HELP = "Keys" + __doc__.split("Keys", 1)[1]


class Keys:
    """Raw, non-blocking terminal keys (a context manager: the terminal is restored on exit)."""

    def __enter__(self):
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, *exc):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def read(self) -> list[str]:
        out: list[str] = []
        while select.select([sys.stdin], [], [], 0)[0]:
            data = os.read(self.fd, 64).decode("utf-8", "ignore")
            i = 0
            while i < len(data):
                if data[i] == "\x1b":
                    if data[i : i + 3] in ("\x1b[A", "\x1b[B"):
                        out.append({"A": "up", "B": "down"}[data[i + 2]])
                        i += 3
                        continue
                    out.append("esc")
                    # swallow the rest of an unknown escape sequence (other arrows, function keys)
                    i += 3 if data[i : i + 2] == "\x1b[" else 1
                    continue
                out.append(data[i])
                i += 1
        return out


class Teleop:
    def __init__(self, cell: Cell | None, q0, tcp_pose, box, task: str | None):
        self.cell = cell  # None = dry run: nothing is sent
        self.box = box  # (min, max) arrays or None
        self.task = task
        self.offset = kin.tool_offset(q0, tcp_pose)
        self.q_cmd = np.array(q0, dtype=float)
        T = kin.tcp(self.q_cmd, self.offset)
        self.target_p = T[:3, 3].copy()
        self.target_R = T[:3, :3].copy()
        self.speed = "slow"
        self.step_i = 1
        self.recording = False
        self.status = ""
        self.lock = threading.Lock()

    # ----- the target -----
    @property
    def step(self) -> float:
        return STEPS[self.step_i]

    def clamp_to_box(self, p: np.ndarray) -> np.ndarray:
        return np.clip(p, self.box[0], self.box[1]) if self.box is not None else p

    def nudge(self, dp=(0.0, 0.0, 0.0), yaw_deg=0.0) -> None:
        cur = kin.tcp(self.q_cmd, self.offset)
        p = self.target_p + np.array(dp) * self.step
        p = self.clamp_to_box(p)
        lead = p - cur[:3, 3]
        n = np.linalg.norm(lead)
        if n > MAX_LEAD_M:
            p = cur[:3, 3] + lead / n * MAX_LEAD_M
        self.target_p = p
        if yaw_deg:
            R = kin.Rz(np.radians(yaw_deg) * (self.step / STEPS[1])) @ self.target_R
            err = np.linalg.norm(kin.rotvec(R @ cur[:3, :3].T))
            if err <= MAX_LEAD_RAD:
                self.target_R = R

    def hold(self) -> None:
        T = kin.tcp(self.q_cmd, self.offset)
        self.target_p, self.target_R = T[:3, 3].copy(), T[:3, :3].copy()

    # ----- one batch of joint targets toward the target -----
    def plan(self) -> tuple[list[float], list[list[float]], float]:
        v_max, w_max = SPEEDS[self.speed]
        q = self.q_cmd.copy()
        times, points, sigma = [], [], 1.0
        for k in range(N_POINTS):
            T = kin.tcp(q, self.offset)
            e_p = self.target_p - T[:3, 3]
            e_r = kin.rotvec(self.target_R @ T[:3, :3].T)
            dp = e_p if np.linalg.norm(e_p) <= v_max * POINT_DT else e_p / np.linalg.norm(e_p) * v_max * POINT_DT
            dr = e_r if np.linalg.norm(e_r) <= w_max * POINT_DT else e_r / np.linalg.norm(e_r) * w_max * POINT_DT
            dq, sigma = kin.dls_step(q, self.offset, np.concatenate([dp, dr]))
            biggest = np.max(np.abs(dq)) / POINT_DT
            if biggest > MAX_JOINT_SPEED:
                dq *= MAX_JOINT_SPEED / biggest
            q = q + dq
            times.append(POINT_DT * (k + 1))
            points.append(q.tolist())
        return times, points, sigma

    # ----- the cell calls (slow ones go in threads so the servo keeps being fed) -----
    def background(self, label: str, fn) -> None:
        def run():
            try:
                with self.lock:
                    self.status = f"{label}..."
                msg = fn()
                with self.lock:
                    self.status = f"{label}: {msg}"
            except CellError as e:
                with self.lock:
                    self.status = f"{label} refused: {e}"

        threading.Thread(target=run, daemon=True).start()

    def gripper(self, open_: bool) -> None:
        if self.cell is None:
            self.status = f"(dry run) gripper {'open' if open_ else 'grip'}"
            return
        c = self.cell
        self.background("gripper open" if open_ else "gripper grip",
                        (lambda: str(c.gripper_open())) if open_ else (lambda: str(c.gripper_close())))

    def record(self, key: str) -> None:
        if self.cell is None:
            self.status = f"(dry run) record key {key}"
            return
        c = self.cell
        if key == "r":
            if self.recording:
                self.status = "already recording: 1 success, 2 failure, 3 discard"
            elif not self.task:
                self.status = "no task: start the script with --task \"...\""
            else:
                self.recording = True
                self.background("record start", lambda: str(c.record_start(self.task)))
        elif not self.recording:
            self.status = "not recording (r starts)"
        else:
            kw = {"1": dict(outcome="success"), "2": dict(outcome="failure"), "3": dict(keep=False)}[key]
            self.recording = False
            self.background("record stop", lambda: str(c.record_stop(**kw)))

    # ----- keys -----
    def handle(self, key: str) -> bool:
        """False = quit."""
        moves = {"w": (1, 0, 0), "s": (-1, 0, 0), "a": (0, 1, 0), "d": (0, -1, 0),
                 "e": (0, 0, 1), "c": (0, 0, -1), "up": (0, 0, 1), "down": (0, 0, -1)}
        if key in moves:
            self.nudge(dp=moves[key])
        elif key in ("[", "]"):
            self.nudge(yaw_deg=STEP_DEG_PER_M * STEPS[1] * (1 if key == "[" else -1))
        elif key in (" ", "esc"):
            self.hold()
        elif key == "o":
            self.gripper(True)
        elif key == "g":
            self.gripper(False)
        elif key in ("+", "="):
            self.step_i = min(self.step_i + 1, len(STEPS) - 1)
        elif key == "-":
            self.step_i = max(self.step_i - 1, 0)
        elif key == "\t":
            self.speed = "fast" if self.speed == "slow" else "slow"
        elif key in ("r", "1", "2", "3"):
            self.record(key)
        elif key == "h":
            self.status = "see the key list above"
            print("\n" + KEYS_HELP)
        elif key == "Q":
            return False
        return True


def load_box(arg, dry_run: bool):
    if arg:
        lo, hi = arg[:3], arg[3:]
        return np.array(lo), np.array(hi)
    if BOX_FILE.exists():
        d = json.loads(BOX_FILE.read_text())
        print(f"workspace box from {BOX_FILE.name}: {d['min']} .. {d['max']} ({d.get('measured', '?')})")
        return np.array(d["min"]), np.array(d["max"])
    if dry_run:
        print("no workspace box (dry run: not needed)")
        return None
    sys.exit(f"no workspace box: run scripts/measure_workspace.py first (or pass --box x0 y0 z0 x1 y1 z1 in m). "
             f"Refusing to move the arm without one.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default=os.environ.get("CELL_HOST"))
    ap.add_argument("--token", default=os.environ.get("CELL_TOKEN"))
    ap.add_argument("--task", help="what the demonstrations do, in words (the dataset's task); needed to record")
    ap.add_argument("--box", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                    help="workspace box in m (base frame), instead of config/workspace_box.json")
    ap.add_argument("--dry-run", action="store_true", help="read the arm, plan, show; send nothing")
    args = ap.parse_args()
    if not args.host or not args.token:
        print("set CELL_HOST and CELL_TOKEN (or --host/--token)", file=sys.stderr)
        return 2
    if not sys.stdin.isatty():
        print("needs a terminal (keys are read from it)", file=sys.stderr)
        return 2

    box = load_box(args.box, args.dry_run)
    cell = Cell(args.host, args.token, timeout_s=10.0)
    if "servo" not in cell.capabilities()["commands"]:
        print("this robot has no servo", file=sys.stderr)
        return 2
    st = cell.state()
    if st["mode"] != "ready":
        print(f"robot mode is {st['mode']!r}, not ready: see the docs (enable / recover / freedrive off)", file=sys.stderr)
        return 1
    tp = Teleop(None if args.dry_run else cell, st["position"], st["tcp_pose"], box, args.task)
    p0 = tp.target_p
    if box is not None and (np.any(p0 < box[0] - 1e-3) or np.any(p0 > box[1] + 1e-3)):
        print(f"the tool at {np.round(p0, 3).tolist()} is outside the workspace box: move it inside first "
              f"(by hand / pendant) or re-measure the box", file=sys.stderr)
        return 1

    print(__doc__.split("Keys", 1)[0].split("SAFETY", 1)[0].strip())
    print("\n" + KEYS_HELP)
    print(f"tool at {np.round(p0, 3).tolist()} m. " + ("DRY RUN: nothing is sent." if args.dry_run else
          "Someone at the emergency stop? Press Enter to start the servo, anything else + Enter quits: "), end="")
    if not args.dry_run:
        if input().strip() != "":
            return 0
    else:
        print()

    running_servo = False
    last = time.monotonic()
    tick = 0
    try:
        with Keys() as keys:
            if not args.dry_run:
                cell.servo_start()
                running_servo = True
            while True:
                for k in keys.read():
                    if not tp.handle(k):
                        raise SystemExit(0)
                now = time.monotonic()
                dt = now - last
                last = now
                times, points, sigma = tp.plan()
                if sigma < MIN_SIGMA:
                    tp.hold()
                    tp.status = f"near a singularity (sigma {sigma:.3f}): holding. Move away from it."
                    times, points, sigma = tp.plan()
                # the arm must stay in the box: refuse the batch if a point leaves it
                if box is not None:
                    pts = np.array([kin.tcp(np.array(q), tp.offset)[:3, 3] for q in points])
                    if np.any(pts < box[0] - 0.005) or np.any(pts > box[1] + 0.005):
                        tp.hold()
                        tp.status = "the path would leave the workspace box: holding"
                        times, points, sigma = tp.plan()
                if not args.dry_run:
                    cell.servo(times, points)
                idx = int(np.clip(round(dt / POINT_DT), 1, N_POINTS)) - 1
                tp.q_cmd = np.array(points[idx])
                tick += 1
                if tick % 5 == 0:
                    st = cell.state()
                    if st["mode"] != "ready":
                        tp.status = f"robot mode {st['mode']}: stopping"
                        break
                    if not args.dry_run and np.max(np.abs(np.array(st["position"]) - tp.q_cmd)) > MAX_FOLLOW_ERR:
                        tp.status = "the arm does not follow the commands: stopping"
                        break
                p = kin.tcp(tp.q_cmd, tp.offset)[:3, 3]
                line = (f"\rtool {p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f} m | step {tp.step * 1000:.0f} mm | "
                        f"{tp.speed} | {'REC ' if tp.recording else ''}{tp.status}")
                sys.stdout.write(line[:118].ljust(118))
                sys.stdout.flush()
                time.sleep(max(0.0, TICK_S - (time.monotonic() - now)))
    except KeyboardInterrupt:
        if not args.dry_run:
            print("\r\nCtrl-C: stopping the arm")
            try:
                print(cell.stop())
            except CellError as e:
                print(e)
    except (SystemExit, CellError) as e:
        if isinstance(e, CellError):
            print(f"\r\nnot done: {e}")
    finally:
        if running_servo:
            try:
                print("\r\n" + str(cell.servo_stop()))
            except CellError:
                pass
        if tp.recording and not args.dry_run:
            print("\r\nWARNING: an episode is still recording on the cell: stop it (record_stop) from Python")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
