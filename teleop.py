#!/usr/bin/env python3
"""SO-101 leader arm -> UR3e cell teleop (design: docs/teleop_leader.md).

Joint-to-joint with the tool pitch locked, engaged by a clutch: only the leader's motion while engaged is copied.

    uv run python teleop.py --dry       # no servo: leader angles -> UR targets (state() read-only if reachable)
    uv run python teleop.py             # teleop: space engage/disengage, q quit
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
BASE, SHOULDER, ELBOW, WRIST1, WRIST2, WRIST3 = range(6)  # the UR's capabilities()["joint_names"] order
A2, A3, D5 = -0.24355, -0.2132, 0.08535  # UR3e DH (m)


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


def gripper_01(raw: float, cal: dict) -> float:
    """lerobot's RANGE_0_100 mode as 0..1, inverted for drive_mode 1."""
    lo, hi = cal["range_min"], cal["range_max"]
    g = (min(hi, max(lo, raw)) - lo) / (hi - lo)
    return 1 - g if cal["drive_mode"] == 1 else g


def wrap(a: float) -> float:
    """a in (-pi, pi]."""
    return a - 2 * math.pi * math.ceil((a - math.pi) / (2 * math.pi))


def map_target(q0: list[float], d: dict, s: dict) -> list[float]:
    """UR joint targets from the engage pose q0 and the leader deltas d since engage (rad), s: sign x scale.
    wrist1 holds the tool pitch shoulder + elbow + wrist1 at its engage value; wrist2 is held; the leader's
    wrist_flex is unused."""
    t = list(q0)
    t[BASE] += s["shoulder_pan"] * d["shoulder_pan"]
    t[SHOULDER] += s["shoulder_lift"] * d["shoulder_lift"]
    t[ELBOW] += s["elbow_flex"] * d["elbow_flex"]
    t[WRIST1] -= (t[SHOULDER] - q0[SHOULDER]) + (t[ELBOW] - q0[ELBOW])  # = p0 - shoulder - elbow, exact at d = 0
    t[WRIST3] += s["wrist_roll"] * d["wrist_roll"]
    return t


def clamp_step(prev: list[float], target: list[float], max_step: float) -> list[float]:
    """target, or the step from prev scaled as one vector so no joint moves more than max_step. One factor for
    all joints keeps the pitch lock exact and the direction unchanged (a per-joint clamp would break both)."""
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


def engage(cell: Cell | None, dry: bool, lookahead_s: float) -> list[float]:
    """The UR joints to clutch onto (q0). Not dry: the servo started, its first batch holding q0."""
    q0 = cell.state()["position"] if cell else [0.0] * 6
    if any(math.isnan(v) for v in q0):
        raise CellError(f"no joint position in state(): {q0}")
    if not dry:
        cell.servo_start()
        cell.servo([lookahead_s], [q0])
    return q0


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


def teleop(cfg: dict, dry: bool) -> None:
    cell = open_cell(cfg["host"], dry)
    leader = Leader(cfg["port"], json.loads((CALIBRATION_DIR / f"{cfg['leader_id']}.json").read_text()))
    dt, s, gcfg, lookahead_s = 1 / cfg["rate_hz"], cfg["sign_scale"], cfg["gripper"], cfg["lookahead_s"]
    max_step = cfg["max_speed_rad_s"] * dt
    feed = {"g": None}  # the gripper thread's input
    if not dry:
        threading.Thread(target=gripper_loop, args=(cell, gcfg, feed), daemon=True).start()
    engaged, dry_grip, last_err, overruns, last_warn, held = False, None, "", 0, 0.0, None
    say(
        f"leader {cfg['leader_id']} on {cfg['port']}, cell {cfg['host']}, {cfg['rate_hz']} Hz, "
        f"lookahead {lookahead_s} s, max {cfg['max_speed_rad_s']} rad/s"
    )
    if dry:
        say("DRY RUN, no servo. leader: pan lift elbow wflex roll (deg), g | UR: base shoulder elbow w1 w2 w3 (deg)")
    say("space: engage/disengage, q: quit")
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
                        q0, L0 = engage(cell, dry, lookahead_s), L
                        prev, engaged, dry_grip, held = q0, True, None, None
                        say("engaged")
                    if engaged:
                        step = clamp_step(prev, map_target(q0, {m: L[m] - L0[m] for m in L}, s), max_step)
                        near = singularity(prev, step, cfg["singularity_margin"])
                        if near != held:  # once per change
                            say(f"holding, {near}: move the leader back" if near else "moving again")
                            held = near
                        if not near:  # holding stops the whole arm: the pitch lock and the direction stay exact
                            prev = step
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
    s = {"shoulder_pan": 1.0, "shoulder_lift": -1.0, "elbow_flex": 0.8, "wrist_roll": -1.0}
    q0 = [0.3, -1.4, 1.2, -1.37, -1.57, 0.5]
    p0 = q0[SHOULDER] + q0[ELBOW] + q0[WRIST1]
    assert map_target(q0, dict.fromkeys(s, 0.0), s) == q0, "engage must not jump"
    for _ in range(1000):
        prev = map_target(q0, {k: rng.uniform(-1, 1) for k in s}, s)
        t = map_target(q0, {k: rng.uniform(-1, 1) for k in s}, s)
        assert math.isclose(t[SHOULDER] + t[ELBOW] + t[WRIST1], p0, abs_tol=1e-9), "pitch lock"
        assert t[WRIST2] == q0[WRIST2]
        c = clamp_step(prev, t, 0.02)
        assert max(abs(a - b) for a, b in zip(c, prev)) <= 0.02 + 1e-12, "clamp bounds the step"
        assert math.isclose(c[SHOULDER] + c[ELBOW] + c[WRIST1], p0, abs_tol=1e-9), "pitch lock after the clamp"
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
        teleop(cfg, a.dry)
    except KeyboardInterrupt:  # Ctrl-C: teleop() already stopped the servo and closed the port
        pass


if __name__ == "__main__":
    main()
