#!/usr/bin/env python3
"""SO-101 leader arm -> UR3e cell teleop (design: docs/teleop_leader.md).

Joint-to-joint, engaged by a clutch: only the leader's motion while engaged is copied.

    uv run python teleop.py --dry       # no servo: leader angles -> UR targets (state() read-only if reachable)
    uv run python teleop.py             # teleop: space engage/disengage, c save the leader's shape, q quit
    uv run python teleop.py selftest    # assert-based checks of the pure logic, no hardware

Knobs in teleop.json; CELL_TOKEN from the environment or .env. Someone stays at the e-stop for every non-dry run.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import select
import shutil
import sys
import termios
import threading
import time
import tty
from contextlib import contextmanager
from pathlib import Path

import scservo_sdk as scs
from cell_api import Cell, CellError

ROOT = Path(__file__).resolve().parent
CALIBRATION_DIR = Path.home() / ".cache/huggingface/lerobot/calibration/teleoperators/so_leader"
MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")  # ids 1-6
HOMING_OFFSET, PRESENT_POSITION = 31, 56  # STS3215 registers, 2 bytes each
OPERATING_MODE, TORQUE_ENABLE, GOAL_POSITION, GOAL_SPEED = 33, 40, 42, 46  # 1, 1, 2, 2 bytes
MATCH_SPEED, MATCH_TOL = 400, math.radians(2)  # the leader moving itself: steps/s (~35 deg/s); done within
BASE, SHOULDER, ELBOW, WRIST1, WRIST2, WRIST3 = range(6)  # the UR's capabilities()["joint_names"] order
SHAPE = {"shoulder_pan": BASE, "shoulder_lift": SHOULDER, "elbow_flex": ELBOW, "wrist_flex": WRIST1}  # matched
A2, A3, D5 = -0.24365, -0.21325, 0.08535  # UR3 DH (m): the cell's capabilities()["robot"]; UR3e's are 2 cm off
DH = ((0.1519, 0, math.pi / 2), (0, A2, 0), (0, A3, 0), (0.11235, 0, math.pi / 2), (D5, 0, -math.pi / 2),
      (0.0819, 0, 0))  # (d, a, alpha) per joint


class LeaderError(Exception):
    """The leader didn't answer a read."""


def load_dotenv(path: Path) -> None:
    """Populate os.environ from a .env file without overriding already-set variables."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


# ----- pure logic (selftest)
def joint_rad(raw: float, cal: dict) -> float:
    """lerobot's DEGREES mode in rad: 0 at the middle of the calibrated range, negated for drive_mode 1."""
    rad = math.radians((raw - (cal["range_min"] + cal["range_max"]) / 2) * 360 / 4095)
    return -rad if cal["drive_mode"] == 1 else rad


def joint_raw(rad: float, cal: dict) -> int:
    """joint_rad's inverse in servo ticks, clamped to the calibrated range."""
    rad = -rad if cal["drive_mode"] == 1 else rad
    raw = round((cal["range_min"] + cal["range_max"]) / 2 + math.degrees(rad) * 4095 / 360)
    return min(cal["range_max"], max(cal["range_min"], raw))


def gripper_01(raw: float, cal: dict) -> float:
    """lerobot's RANGE_0_100 mode as 0..1, inverted for drive_mode 1."""
    lo, hi = cal["range_min"], cal["range_max"]
    g = (min(hi, max(lo, raw)) - lo) / (hi - lo)
    return 1 - g if cal["drive_mode"] == 1 else g


def shape_offsets(q: list[float], L: dict, s: dict) -> dict:
    """With the leader posed like the UR: per SHAPE motor, the UR angle minus the leader's, signed as in s."""
    return {m: q[j] - math.copysign(1, s[m]) * L[m] for m, j in SHAPE.items()}


def leader_shape(q: list[float], off: dict, s: dict) -> dict:
    """The leader angles that pose it like the UR at q (shape_offsets' inverse)."""
    return {m: math.copysign(1, s[m]) * (q[j] - off[m]) for m, j in SHAPE.items()}


def wrap(a: float) -> float:
    """a in (-pi, pi]."""
    return a - 2 * math.pi * math.ceil((a - math.pi) / (2 * math.pi))


def map_target(q0: list[float], d: dict, s: dict) -> list[float]:
    """UR joint targets from the engage pose q0 and the leader deltas d since engage (rad), s: sign x scale.
    Joint for joint: wrist_flex drives wrist1, wrist_roll wrist3; wrist2 is held."""
    t = list(q0)
    t[BASE] += s["shoulder_pan"] * d["shoulder_pan"]
    t[SHOULDER] += s["shoulder_lift"] * d["shoulder_lift"]
    t[ELBOW] += s["elbow_flex"] * d["elbow_flex"]
    t[WRIST1] += s["wrist_flex"] * d["wrist_flex"]
    t[WRIST3] += s["wrist_roll"] * d["wrist_roll"]
    return t


def clamp_step(prev: list[float], target: list[float], max_step: float) -> list[float]:
    """target, or the step from prev scaled as one vector so no joint moves more than max_step. One factor for
    all joints keeps the direction unchanged (a per-joint clamp would bend it)."""
    biggest = max(abs(t - p) for t, p in zip(target, prev))
    if biggest <= max_step:
        return list(target)
    k = max_step / biggest
    return [p + k * (t - p) for t, p in zip(target, prev)]


def reach(q: list[float]) -> float:
    """The wrist's horizontal distance from the base axis, past the shoulder offset (m; signed)."""
    return (A2 * math.cos(q[SHOULDER]) + A3 * math.cos(q[SHOULDER] + q[ELBOW])
            + D5 * math.sin(q[SHOULDER] + q[ELBOW] + q[WRIST1]))


def singularity(prev: list[float], new: list[float], margin: dict) -> str | None:
    """Which singularity the step prev -> new goes deeper into the margin of, else None. A UR's |det J| is
    |A2 A3 sin(elbow) sin(wrist2) reach|; wrist2 is held, so only the elbow and the shoulder are reachable. Moving
    out of a margin (engaged inside one) is allowed; crossing a singularity counts as deeper."""
    for name, f, m in (
        ("elbow: arm nearly straight", lambda q: math.sin(q[ELBOW]), math.sin(math.radians(margin["elbow_deg"]))),
        ("shoulder: wrist nearly over the base", reach, margin["shoulder_m"]),
    ):
        fp = f(prev)
        fn = f(new) * math.copysign(1, fp)  # > 0 on prev's side
        if fn < m and fn < abs(fp):
            return name
    return None


def flange(q: list[float]) -> tuple[list[list[float]], list[float]]:
    """The flange's rotation (3x3) and position (m) in the base frame: UR3 forward kinematics."""
    R, p = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0, 0.0, 0.0]
    for th, (d, a, al) in zip(q, DH):
        ct, st, ca, sa = math.cos(th), math.sin(th), math.cos(al), math.sin(al)
        A, t = [[ct, -st * ca, st * sa], [st, ct * ca, -ct * sa], [0.0, sa, ca]], [a * ct, a * st, d]
        p = [p[i] + sum(R[i][k] * t[k] for k in range(3)) for i in range(3)]
        R = [[sum(R[i][k] * A[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return R, p


def tool_offset(q: list[float], tcp_pose: list[float]) -> list[float]:
    """The TCP in the flange frame, from the cell's tcp_pose ([x, y, z, ...], base frame) at joints q."""
    R, p = flange(q)
    return [sum(R[k][i] * (tcp_pose[k] - p[k]) for k in range(3)) for i in range(3)]


def tip_z(q: list[float], tool: list[float]) -> float:
    """The TCP's height (m, base frame) at joints q."""
    R, p = flange(q)
    return p[2] + sum(R[2][k] * tool[k] for k in range(3))


def guarded_step(prev: list[float], target: list[float], max_step: float, margin: dict,
                 gap=None) -> tuple[list[float], str | None]:
    """The clamped step towards target and the singularity (or floor) it is held off from (None). gap(q): the
    TCP's height above the floor (m; None: no floor); a step that ends below it and lower than prev is held, so the
    tool never pushes into the table (the UR's protective stop). A hold keeps shoulder, elbow and wrist1; base and
    wrist3 still follow, they don't change |det J| nor the height of a tool along the wrist3 axis."""
    step = clamp_step(prev, target, max_step)
    near = singularity(prev, step, margin)
    if not near and gap and gap(step) < min(0.0, gap(prev)):
        near = "floor: the tool at floor_z_m"
    if near:
        step = clamp_step(prev, [target[i] if i in (BASE, WRIST3) else p for i, p in enumerate(prev)], max_step)
    return step, near


def gripper_want(g: float, state: str | None, close_above: float, open_below: float) -> str | None:
    """Hysteresis: "close" above close_above, "open" below open_below, else state unchanged (None: unknown)."""
    if g > close_above:
        return "close"
    if g < open_below:
        return "open"
    return state


# ----- hardware
class Leader:
    """The SO-101 leader on its serial bus: read() gives joint angles (rad) and the gripper (0..1)."""

    def __init__(self, port: str, cal: dict):
        self.cal = cal
        self.port = scs.PortHandler(port)
        self.port.setBaudRate(1_000_000)  # opens the port (pyserial raises if it can't)
        self.ph = scs.PacketHandler(0)  # little-endian, as the STS3215 expects
        for m in MOTORS:
            raw, res, _ = self.ph.read2ByteTxRx(self.port, cal[m]["id"], HOMING_OFFSET)
            if res != scs.COMM_SUCCESS:
                raise LeaderError(f"leader {m} (id {cal[m]['id']}): {self.ph.getTxRxResult(res)}")
            offset = scs.SCS_TOHOST(raw, 11)  # sign-magnitude, sign bit 11
            if offset != cal[m]["homing_offset"]:
                raise LeaderError(
                    f"leader calibrated with another file: {m} homing offset is {offset}, "
                    f"the file says {cal[m]['homing_offset']}"
                )
        self.sync = scs.GroupSyncRead(self.port, self.ph, PRESENT_POSITION, 2)
        for m in MOTORS:
            self.sync.addParam(cal[m]["id"])
        self.roll = self.last_roll = None

    def read(self) -> tuple[dict, float]:
        """Joint angles (rad; wrist_roll accumulated, so its wrap point never reads as a turn) and gripper 0..1."""
        res = self.sync.txRxPacket()
        if res != scs.COMM_SUCCESS:
            raise LeaderError(f"leader read failed: {self.ph.getTxRxResult(res)}")
        raw = {m: self.sync.getData(self.cal[m]["id"], PRESENT_POSITION, 2) for m in MOTORS}
        angles = {m: joint_rad(raw[m], self.cal[m]) for m in MOTORS[:5]}
        roll = angles["wrist_roll"]
        self.roll = roll if self.roll is None else self.roll + wrap(roll - self.last_roll)
        self.last_roll = roll
        angles["wrist_roll"] = self.roll
        return angles, gripper_01(raw["gripper"], self.cal["gripper"])

    def _write(self, m: str, addr: int, value: int) -> None:
        write = self.ph.write1ByteTxRx if addr == TORQUE_ENABLE else self.ph.write2ByteTxRx
        res, _ = write(self.port, self.cal[m]["id"], addr, value)
        if res != scs.COMM_SUCCESS:
            raise LeaderError(f"leader {m}: {self.ph.getTxRxResult(res)}")

    def move_to(self, target: dict) -> dict:
        """Drives these motors to target (rad, as read() gives them) at MATCH_SPEED, then switches their torque
        off again so the leader is free in the hand. Returns how far each ended from target (rad): more than
        MATCH_TOL where the target is outside the calibrated range or a hand held the leader back."""
        goal = {m: joint_raw(target[m], self.cal[m]) for m in target}
        reach = {m: joint_rad(goal[m], self.cal[m]) for m in target}
        L, _ = self.read()
        if all(abs(L[m] - reach[m]) <= MATCH_TOL for m in target):
            return {m: L[m] - target[m] for m in target}
        for m in target:
            mode, res, _ = self.ph.read1ByteTxRx(self.port, self.cal[m]["id"], OPERATING_MODE)
            if res != scs.COMM_SUCCESS or mode != 0:
                raise LeaderError(f"leader {m} not in position mode ({mode}): not moving it")
        steps = max(abs(goal[m] - self.sync.getData(self.cal[m]["id"], PRESENT_POSITION, 2)) for m in target)
        try:
            for m in target:  # torque on holding where it is, then the goals at MATCH_SPEED: no jump
                self._write(m, GOAL_POSITION, self.sync.getData(self.cal[m]["id"], PRESENT_POSITION, 2))
                self._write(m, TORQUE_ENABLE, 1)
                self._write(m, GOAL_SPEED, MATCH_SPEED)
            for m in target:
                self._write(m, GOAL_POSITION, goal[m])
            deadline = time.monotonic() + steps / MATCH_SPEED + 1
            while time.monotonic() < deadline:
                L, _ = self.read()
                if all(abs(L[m] - reach[m]) <= MATCH_TOL for m in target):
                    break
                time.sleep(0.02)
        finally:
            stuck = []
            for m in target:
                for _ in range(3):
                    try:
                        self._write(m, TORQUE_ENABLE, 0)
                        break
                    except Exception:  # LeaderError, or the port gone (OSError)
                        pass
                else:
                    stuck.append(m)
            if stuck:
                raise LeaderError(f"leader torque still on ({', '.join(stuck)}): power-cycle the leader")
        L, _ = self.read()
        return {m: L[m] - target[m] for m in target}

    def close(self) -> None:
        self.port.closePort()


def say(msg: str) -> None:
    """One line, over the dry run's status line."""
    print(f"\r\033[K{msg}", flush=True)


@contextmanager
def keypresses():
    """Single keys without Enter (Ctrl-C still works); the terminal restored on exit."""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    try:
        yield lambda: os.read(fd, 1).decode(errors="ignore") if select.select([fd], [], [], 0)[0] else ""
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def open_cell(host: str, dry: bool) -> Cell | None:
    """The cell; in a dry run None when there is no token or the cell isn't reachable (targets from zero joints)."""
    load_dotenv(ROOT / ".env")
    token = os.environ.get("CELL_TOKEN")
    if not token:
        if not dry:
            sys.exit("CELL_TOKEN not set (environment or .env)")
        say("no CELL_TOKEN: UR targets shown from zero joints")
        return None
    cell = Cell(host, token)
    if dry:
        try:
            cell.state()
        except CellError as e:
            say(f"cell not reachable ({e}): UR targets shown from zero joints")
            return None
    return cell


def ur_joints(cell: Cell | None) -> list[float]:
    q = cell.state()["position"] if cell else [0.0] * 6
    if any(math.isnan(v) for v in q):
        raise CellError(f"no joint position in state(): {q}")
    return q


def save_offsets(path: Path, leader_id: str, off: dict) -> None:
    """Into the config file under leader_offset.<leader_id>, keeping its one-key-per-line layout."""
    cfg = json.loads(path.read_text())
    cfg.setdefault("leader_offset", {})[leader_id] = {m: round(v, 4) for m, v in off.items()}
    path.write_text("{\n" + ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in cfg.items()) + "\n}\n")


def engage(cell: Cell | None, dry: bool, lookahead_s: float) -> tuple[list[float], list[float] | None]:
    """The UR joints to clutch onto (q0) and the TCP in the flange frame (None without the cell). Not dry: the
    servo started, its first batch holding q0."""
    q0 = ur_joints(cell)
    tool = None
    if cell:
        tcp = cell.state()["tcp_pose"]
        if any(math.isnan(v) for v in tcp[:3]):
            raise CellError(f"no tcp_pose in state(): {tcp}")
        tool = tool_offset(q0, tcp)
    if not dry:
        cell.servo_start()
        cell.servo([lookahead_s], [q0])
    return q0, tool


def disengage(cell: Cell | None, dry: bool, feed: dict) -> None:
    """The arm stops where it is; prints how the cell's servo loop kept its timing."""
    feed["g"] = None
    if dry:
        say("disengaged")
        return
    try:
        say(f"disengaged. servo_stop: {cell.servo_stop()}")
    except CellError as e:
        say(f"disengaged. servo_stop: {e}")


def gripper_loop(cell: Cell, gcfg: dict, feed: dict) -> None:
    """The gripper's own thread, as gripper_open/close block until the gripper stops. feed["g"] is the leader's
    latest value while engaged, else None: the state resets then, so engaging syncs the gripper to the leader."""
    state = None
    while True:
        g = feed["g"]
        want = None if g is None else gripper_want(g, state, gcfg["close_above"], gcfg["open_below"])
        if want != state:
            state = want
            if want:
                try:
                    say(f"gripper {want}: {(cell.gripper_close if want == 'close' else cell.gripper_open)()}")
                except CellError as e:
                    say(f"gripper {want}: {e}")
        time.sleep(0.02)


def teleop(cfg: dict, dry: bool, path: Path) -> None:
    cell = open_cell(cfg["host"], dry)
    leader = Leader(cfg["port"], json.loads((CALIBRATION_DIR / f"{cfg['leader_id']}.json").read_text()))
    dt, s, gcfg, lookahead_s = 1 / cfg["rate_hz"], cfg["sign_scale"], cfg["gripper"], cfg["lookahead_s"]
    max_step = cfg["max_speed_rad_s"] * dt
    feed = {"g": None}  # the gripper thread's input
    off = cfg.get("leader_offset", {}).get(cfg["leader_id"])  # None: no shape matching on engage
    if not dry:
        threading.Thread(target=gripper_loop, args=(cell, gcfg, feed), daemon=True).start()
    engaged, dry_grip, last_err, overruns, last_warn, held = False, None, "", 0, 0.0, None
    say(
        f"leader {cfg['leader_id']} on {cfg['port']}, cell {cfg['host']}, {cfg['rate_hz']} Hz, "
        f"lookahead {lookahead_s} s, max {cfg['max_speed_rad_s']} rad/s"
    )
    if dry:
        say("DRY RUN, no servo. leader: pan lift elbow wflex roll (deg), g | UR: base shoulder elbow w1 w2 w3 (deg)")
    say("space: engage/disengage, c: save the leader's pose as the UR's shape, q: quit")
    if not off:
        say(f"no shape saved for leader {cfg['leader_id']}: pose it like the UR and press c, or engages won't match")
    try:
        with keypresses() as key:
            next_tick = time.monotonic()
            while True:
                k = key()
                if k == "q":
                    break
                t0 = time.perf_counter()
                try:
                    L, g = leader.read()
                    read_ms = (time.perf_counter() - t0) * 1000
                    last_err = ""
                    g = 1 - g if gcfg["invert"] else g
                    if k == " " and engaged:
                        engaged = False
                        disengage(cell, dry, feed)
                    elif k == " ":
                        if off and cell:  # the leader into the UR's shape first; the UR holds still (no servo yet)
                            say("posing the leader like the UR (hands off it)...")
                            miss = leader.move_to(leader_shape(ur_joints(cell), off, s))
                            far = [f"{m} {math.degrees(d):+.0f}" for m, d in miss.items() if abs(d) > 2 * MATCH_TOL]
                            if far:
                                say(f"leader short of the UR's shape (deg): {', '.join(far)}")
                            L, _ = leader.read()
                            t0 = time.perf_counter()  # the match's seconds aren't a late tick
                        say("starting the servo...")
                        (q0, tool), L0 = engage(cell, dry, lookahead_s), L
                        gap = (lambda q: tip_z(q, tool) - cfg["floor_z_m"]) if tool else None
                        prev, engaged, dry_grip, held = q0, True, None, None
                        say("engaged")
                    elif k == "c" and not engaged:
                        if cell:
                            off = shape_offsets(ur_joints(cell), L, s)
                            save_offsets(path, cfg["leader_id"], off)
                            say(f"shape saved to {path.name}: from now on engaging first poses the leader like the UR")
                            t0 = time.perf_counter()  # the cell read and the file write aren't a late tick
                        else:
                            say("c needs the cell: no UR pose to match")
                    if engaged:
                        target = map_target(q0, {m: L[m] - L0[m] for m in L}, s)
                        prev, near = guarded_step(prev, target, max_step, cfg["singularity_margin"], gap)
                        if near != held:  # once per change
                            say(f"holding, {near}: move the leader back" if near else "moving again")
                            held = near
                        if not dry:
                            cell.servo([lookahead_s], [prev])
                        feed["g"] = g
                except (LeaderError, OSError, CellError) as e:  # OSError: the serial port itself (unplugged)
                    if str(e) != last_err:  # once, not at every tick
                        say(str(e))
                        last_err = str(e)
                    if engaged:
                        engaged = False
                        disengage(cell, dry, feed)
                if dry and not last_err:
                    line = " ".join(f"{math.degrees(L[m]):+4.0f}" for m in MOTORS[:5]) + f"  g {g:.2f}"
                    if engaged:
                        dry_grip = gripper_want(g, dry_grip, gcfg["close_above"], gcfg["open_below"])
                        line += f" {dry_grip or '-':5} | UR " + " ".join(f"{math.degrees(v):+4.0f}" for v in prev)
                    line = f"{line}  {read_ms:.1f}ms"[: shutil.get_terminal_size().columns - 1]  # a wrapped line
                    print(f"\r\033[K{line}", end="", flush=True)  # can't be redrawn in place
                busy = time.perf_counter() - t0
                now = time.monotonic()
                if busy > dt:
                    overruns += 1
                    if now - last_warn >= 1:  # at most one warning a second
                        say(f"warning: tick took {busy * 1000:.0f} ms > {dt * 1000:.0f} ms ({overruns} since last)")
                        overruns, last_warn = 0, now
                next_tick += dt
                if next_tick > now:
                    time.sleep(next_tick - now)
                else:
                    next_tick = now
    finally:
        if engaged:
            disengage(cell, dry, feed)
        leader.close()
        print()


def selftest() -> None:
    """Assert-based checks of the pure logic: no leader, no cell."""
    rng = random.Random(0)
    s = {"shoulder_pan": 1.0, "shoulder_lift": -1.0, "elbow_flex": 0.8, "wrist_flex": -1.0, "wrist_roll": -1.0}
    q0 = [0.3, -1.4, 1.2, -1.37, -1.57, 0.5]
    assert map_target(q0, dict.fromkeys(s, 0.0), s) == q0, "engage must not jump"
    L = {"shoulder_pan": 0.2, "shoulder_lift": -1.8, "elbow_flex": 1.5, "wrist_flex": 1.4, "wrist_roll": 3.0}
    off = shape_offsets(q0, L, s)
    shape = leader_shape(q0, off, s)
    assert all(math.isclose(shape[m], L[m]) for m in SHAPE), "the saved pose comes back"
    q1 = [v + 0.1 for v in q0]
    assert all(math.isclose(leader_shape(q1, off, s)[m] - L[m], math.copysign(0.1, s[m])) for m in SHAPE)
    for _ in range(1000):
        prev = map_target(q0, {k: rng.uniform(-1, 1) for k in s}, s)
        d = {k: rng.uniform(-1, 1) for k in s}
        t = map_target(q0, d, s)
        assert math.isclose(t[WRIST1], q0[WRIST1] + s["wrist_flex"] * d["wrist_flex"]), "wrist_flex drives wrist1"
        assert t[WRIST2] == q0[WRIST2]
        c = clamp_step(prev, t, 0.02)
        assert max(abs(a - b) for a, b in zip(c, prev)) <= 0.02 + 1e-12, "clamp bounds the step"
    margin = {"elbow_deg": 15, "shoulder_m": 0.1}
    assert math.isclose(reach([math.radians(v) for v in (-23, -117, -61, -89, 88, -4)]), 0.4089, abs_tol=1e-4)
    for _ in range(1000):  # a step the guard lets through never ends deeper inside a margin, nor across
        prev = [rng.uniform(-math.pi, math.pi) for _ in range(6)]
        new = [v + rng.uniform(-0.3, 0.3) for v in prev]
        if not singularity(prev, new, margin):
            for f, m in ((lambda q: math.sin(q[ELBOW]), math.sin(math.radians(15))), (reach, 0.1)):
                assert f(new) * math.copysign(1, f(prev)) >= min(m, abs(f(prev))) - 1e-12
    elbow = lambda e: [0.0, -1.0, e, -1.0, 1.5, 0.0]  # reach ~0.3 m
    assert singularity(elbow(-0.30), elbow(-0.35), margin) is None, "away from straight"
    assert singularity(elbow(-0.30), elbow(-0.25), margin).startswith("elbow"), "into the margin"
    assert singularity(elbow(-0.10), elbow(-0.15), margin) is None, "out of the margin"
    assert singularity(elbow(-0.10), elbow(-0.05), margin).startswith("elbow"), "deeper"
    assert singularity(elbow(-0.02), elbow(0.03), margin).startswith("elbow"), "across"
    assert singularity(q0, [v + 0.01 for v in q0], margin) is None
    held = elbow(-0.20)  # inside the margin, the target deeper
    step, near = guarded_step(held, [0.2, -1.0, -0.15, -1.0, 1.5, -0.2], 0.02, margin)
    assert near and step[1:4] == held[1:4] and math.isclose(step[0], 0.02) and math.isclose(step[5], -0.02), step
    down = [math.radians(v) for v in (-86.9, -71.8, -99.8, -98.4, 90, 12.6)]  # the cell's tool-down pose
    R, f = flange(down)
    assert all(math.isclose(R[i][2], z, abs_tol=1e-3) for i, z in enumerate((0, 0, -1))), "flange points down"
    tool = [0.01, 0.02, 0.15]
    tcp = [f[i] + sum(R[i][k] * tool[k] for k in range(3)) for i in range(3)]
    assert all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(tool_offset(down, tcp), tool)), "offset round trip"
    assert math.isclose(tip_z(down, tool), tcp[2], abs_tol=1e-12)
    gap = lambda q: tip_z(q, tool) - (tcp[2] - 0.0005)  # the floor 0.5 mm under the tool
    moves = [map_target(down, {**dict.fromkeys(s, 0.0), "shoulder_lift": v}, s) for v in (-0.01, 0.01)]
    lower, upper = sorted(moves, key=lambda q: tip_z(q, tool))
    assert tip_z(lower, tool) < tcp[2] - 0.0005 < tcp[2] < tip_z(upper, tool), "1 cm of shoulder moves the tool mm"
    assert guarded_step(down, lower, 0.02, margin, gap)[1].startswith("floor"), "into the floor: held"
    assert guarded_step(down, upper, 0.02, margin, gap)[1] is None, "up from the floor: allowed"
    assert guarded_step(down, lower, 0.02, margin)[1] is None, "no floor without gap"
    small = [v + 0.01 for v in q0]
    assert clamp_step(q0, small, 0.02) == small, "small steps pass unchanged"

    roll = {"drive_mode": 0, "range_min": 0, "range_max": 4095}
    step = wrap(joint_rad(5, roll) - joint_rad(4090, roll))
    assert 0 < step < 0.02, step  # 10 ticks forward across the wrap point
    assert wrap(-math.pi) == math.pi and wrap(0.0) == 0.0

    state, seen = None, []
    for g in [0.5, 0.3, 0.45, 0.55, 0.59, 0.61, 0.55, 0.41, 0.45, 0.39]:
        state = gripper_want(g, state, 0.6, 0.4)
        seen.append(state)
    assert seen == [None, "open", "open", "open", "open", "close", "close", "close", "close", "open"], seen

    lift = {"drive_mode": 0, "homing_offset": -1519, "range_min": 866, "range_max": 3279}  # leader_mosaico_01
    assert joint_rad(2072.5, lift) == 0  # the middle of the calibrated range
    assert math.isclose(joint_rad(2072.5 + 4095 / 4, lift), math.pi / 2)
    assert math.isclose(joint_rad(3000, {**lift, "drive_mode": 1}), -joint_rad(3000, lift))
    for cal in (lift, {**lift, "drive_mode": 1}):
        assert all(joint_raw(joint_rad(r, cal), cal) == r for r in range(866, 3280)), "joint_raw inverts"
        assert {joint_raw(v, cal) for v in (-10.0, 10.0)} == {866, 3279}, "clamped to the calibrated range"
    grip = {"drive_mode": 0, "range_min": 2030, "range_max": 3314}  # leader_mosaico_01
    assert [gripper_01(r, grip) for r in (2030, 2672, 3314, 5000, 0)] == [0, 0.5, 1, 1, 0]
    assert gripper_01(2030, {**grip, "drive_mode": 1}) == 1
    assert scs.SCS_TOHOST(0x800 | 1519, 11) == -1519 and scs.SCS_TOHOST(1589, 11) == 1589  # Homing_Offset
    print("selftest ok")


def main() -> None:
    p = argparse.ArgumentParser(description="SO-101 leader arm -> UR3e teleop (docs/teleop_leader.md)")
    p.add_argument("command", nargs="?", choices=["selftest"], help="checks of the pure logic, no hardware")
    p.add_argument("--dry", action="store_true", help="no servo: print leader angles -> UR targets")
    p.add_argument("--config", type=Path, default=ROOT / "teleop.json")
    p.add_argument("--port", help="the leader's serial port (overrides the config)")
    p.add_argument("--leader-id", help="the leader's lerobot calibration id (overrides the config)")
    a = p.parse_args()
    if a.command == "selftest":
        return selftest()
    cfg = json.loads(a.config.read_text())
    cfg["port"] = a.port or cfg["port"]
    cfg["leader_id"] = a.leader_id or cfg["leader_id"]
    try:
        teleop(cfg, a.dry, a.config)
    except KeyboardInterrupt:  # Ctrl-C: teleop() already stopped the servo and closed the port
        say("stopped by Ctrl-C")


if __name__ == "__main__":
    main()
