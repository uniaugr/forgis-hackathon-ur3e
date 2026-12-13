"""Gamepad teleop for the UR3 cell from the laptop (8BitDo or any SDL-supported pad), via cell_api's servo.

For record_episode.py jog --custom, see JogControls below. The standalone controls are:

All 6 degrees of freedom, in two modes (Y switches between them), like the pendant's Move tab:
  TCP mode (start): the tool moves along the base frame's X/Y/Z and turns about RX/RY/RZ, around its own tip;
                    the stick directions copy the pendant's arrows (Feature: Base).
  Joint mode:       each joint on its own, like the pendant's Move Joints.
The script turns the stick commands into joint velocities (inverse kinematics) and streams them with servo().
Uses SDL's GameController mapping, so the button names are the same on 8BitDo, Xbox or PlayStation pads.

  always          HOLD LB deadman (nothing moves without it) · RB held: fast · Y: switch mode
                  A / B gripper close / open · Start: quit (servo stopped cleanly)
                  TCP mode                      Joint mode
  left stick      up X-, down X+, left Y-, right Y+     X: base (j0)     Y: shoulder (j1)
  LT / RT         Z- (down) / Z+ (up)                   wrist 3 (j5) - / +
  right stick     up RY-, down RY+, left RX+, right RX- Y: elbow (j2)    X: wrist 1 (j3)
  d-pad L / R     RZ+ / RZ-                             wrist 2 (j4)

Run:  python scripts/gamepad_teleop.py --probe      # nothing moves, shows what the pad sends
      python scripts/gamepad_teleop.py              # drives the arm (someone at the e-stop!)
      python scripts/gamepad_teleop.py --record "Pick up the block and place it in the tray"
With --record, Start quits teleop and keeps the episode for upload.
Reads CELL_TOKEN or the workspace key.txt; CELL_HOST defaults to 192.168.252.40.
"""
import argparse
from contextlib import AbstractContextManager, nullcontext
import os
from pathlib import Path
import select
import sys
import threading
import time

import numpy as np
import pygame
from pygame._sdl2 import controller as sdlc

from cell_api import Cell, CellError, NoAnswer, Unreachable

if not __package__:  # Support direct invocation from any working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.cell_config import DEFAULT_HOST, read_cell_token
from utils.episode_recorder import EpisodeRecorder, episode_task
from utils import ur_kinematics as kin   # utils/ur_kinematics.py (UR3 CB3 forward kinematics + damped least squares)

DT = 0.04            # loop period (s): one servo() call per tick (~30 ms on the event Wi-Fi), as fast as it goes
HORIZON = 0.2        # s: each batch extends the current velocity this far ahead, so a late packet doesn't stutter
STEP = 0.04          # s between points in a batch
SLOW, FAST = 0.12, 0.35   # rad/s (the cell caps joints at 0.5 rad/s)
MAX_LEAD = 0.09      # rad: no point more than this from the real arm (cell refuses > 0.1)
DEADZONE = 0.15
# TCP mode
LIN_SLOW, LIN_FAST = 0.03, 0.08   # m/s of the tool tip
ANG_SLOW, ANG_FAST = 0.15, 0.40   # rad/s of the tool
JOINT_MAX = 0.45     # rad/s: inverse kinematics scaled down so no joint goes faster (cell cap 0.5)
SINGULAR = 0.02      # Jacobian's smallest singular value under which TCP motion is slowed (near a singularity)
Z_MIN = 0.0          # m: in TCP mode the tool tip doesn't go below this height in the base frame (robot's mount plane)


def axis(pad, a):
    v = pad.get_axis(a) / 32767.0
    return 0.0 if abs(v) < DEADZONE else max(-1.0, min(1.0, v))


class XInputUSB:
    """An Xbox 360 (X-input) pad read straight over USB with libusb. macOS has no driver for X-input, so SDL
    doesn't see it: this covers e.g. the 8BitDo Ultimate 2C dongle in its default mode. Same get_axis /
    get_button interface as SDL's Controller, with SDL's conventions (Y axes positive down)."""

    # (vendor, product) of X-input pads to look for; 8BitDo's vendor id is 0x2dc8
    IDS = [(0x2DC8, None), (0x045E, 0x028E)]
    # report byte 2 / byte 3 bits -> SDL button
    BUTTONS = {
        (2, 0): pygame.CONTROLLER_BUTTON_DPAD_UP, (2, 1): pygame.CONTROLLER_BUTTON_DPAD_DOWN,
        (2, 2): pygame.CONTROLLER_BUTTON_DPAD_LEFT, (2, 3): pygame.CONTROLLER_BUTTON_DPAD_RIGHT,
        (2, 4): pygame.CONTROLLER_BUTTON_START, (2, 5): pygame.CONTROLLER_BUTTON_BACK,
        (2, 6): pygame.CONTROLLER_BUTTON_LEFTSTICK, (2, 7): pygame.CONTROLLER_BUTTON_RIGHTSTICK,
        (3, 0): pygame.CONTROLLER_BUTTON_LEFTSHOULDER, (3, 1): pygame.CONTROLLER_BUTTON_RIGHTSHOULDER,
        (3, 2): pygame.CONTROLLER_BUTTON_GUIDE, (3, 4): pygame.CONTROLLER_BUTTON_A,
        (3, 5): pygame.CONTROLLER_BUTTON_B, (3, 6): pygame.CONTROLLER_BUTTON_X,
        (3, 7): pygame.CONTROLLER_BUTTON_Y,
    }

    def __init__(self):
        import usb.core
        import usb.util
        import libusb_package

        self._usb = usb
        backend = libusb_package.get_libusb1_backend()
        self.dev = None
        for vid, pid in self.IDS:
            kw = {"idVendor": vid} if pid is None else {"idVendor": vid, "idProduct": pid}
            for d in usb.core.find(find_all=True, backend=backend, **kw):
                if any(i.bInterfaceClass == 0xFF and i.bInterfaceSubClass == 0x5D for i in d.get_active_configuration()):
                    self.dev = d
                    break
            if self.dev:
                break
        if self.dev is None:
            raise LookupError("no X-input pad on USB")
        intf = self.dev.get_active_configuration()[(0, 0)]
        self.ep_in = next(e.bEndpointAddress for e in intf if e.bEndpointAddress & 0x80)
        ep_out = next(e.bEndpointAddress for e in intf if not e.bEndpointAddress & 0x80)
        usb.util.claim_interface(self.dev, 0)
        self.dev.write(ep_out, bytes([0x01, 0x03, 0x06]), timeout=500)  # LED 1: the pad then sends its state
        self.name = f"{self.dev.manufacturer} {self.dev.product} (X-input over USB)"
        self.report = bytes(20)
        self.connected = False
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            try:
                r = bytes(self.dev.read(self.ep_in, 32, timeout=200))
                if len(r) >= 14 and r[0] == 0x00 and r[1] == 0x14:
                    self.report = r
                    self.connected = True
            except self._usb.core.USBTimeoutError:
                pass
            except self._usb.core.USBError:
                self.connected = False
                self.report = bytes(20)
                time.sleep(0.5)

    def attached(self):
        return self.connected

    def get_button(self, b):
        r = self.report
        return next((int(bool(r[byte] >> bit & 1)) for (byte, bit), v in self.BUTTONS.items() if v == b), 0)

    def get_axis(self, a):
        r = self.report
        s16 = lambda i: int.from_bytes(r[i:i + 2], "little", signed=True)  # noqa: E731
        if a == pygame.CONTROLLER_AXIS_LEFTX:
            return s16(6)
        if a == pygame.CONTROLLER_AXIS_LEFTY:
            return max(-32768, min(32767, -s16(8)))
        if a == pygame.CONTROLLER_AXIS_RIGHTX:
            return s16(10)
        if a == pygame.CONTROLLER_AXIS_RIGHTY:
            return max(-32768, min(32767, -s16(12)))
        if a == pygame.CONTROLLER_AXIS_TRIGGERLEFT:
            return r[4] * 32767 // 255
        if a == pygame.CONTROLLER_AXIS_TRIGGERRIGHT:
            return r[5] * 32767 // 255
        return 0


def open_pad():
    pygame.init()
    sdlc.init()
    for i in range(sdlc.get_count()):
        if sdlc.is_controller(i):
            pad = sdlc.Controller(i)
            print("pad:", pad.name)
            return pad
    try:  # macOS can't see X-input pads: read them over USB instead
        pad = XInputUSB()
        print("pad:", pad.name)
        return pad
    except (LookupError, ImportError) as e:
        print("USB X-input fallback:", e)
    raise SystemExit("No gamepad found. Pair/plug the 8BitDo (X-input or macOS mode) and retry.")


def read_inputs(pad):
    pygame.event.pump()
    b = pad.get_button
    return {
        "deadman": b(pygame.CONTROLLER_BUTTON_LEFTSHOULDER),
        "fast": b(pygame.CONTROLLER_BUTTON_RIGHTSHOULDER),
        "close": b(pygame.CONTROLLER_BUTTON_A),
        "open": b(pygame.CONTROLLER_BUTTON_B),
        "quit": b(pygame.CONTROLLER_BUTTON_START),
        "mode": b(pygame.CONTROLLER_BUTTON_Y),
        # one value per joint in -1..1
        "cmd": [
            -axis(pad, pygame.CONTROLLER_AXIS_LEFTX),
            -axis(pad, pygame.CONTROLLER_AXIS_LEFTY),
            -axis(pad, pygame.CONTROLLER_AXIS_RIGHTY),
            axis(pad, pygame.CONTROLLER_AXIS_RIGHTX),
            float(b(pygame.CONTROLLER_BUTTON_DPAD_RIGHT)) - float(b(pygame.CONTROLLER_BUTTON_DPAD_LEFT)),
            axis(pad, pygame.CONTROLLER_AXIS_TRIGGERRIGHT) - axis(pad, pygame.CONTROLLER_AXIS_TRIGGERLEFT),
        ],
    }


class JogControls:
    """Cell jog layout for recorded grasps. The gripper starts open at Grasp Home."""

    def __init__(self):
        self.fast = False
        self.closed = False
        self.neutral_seen = False
        self.previous = set()

    def read(self, pad):
        pygame.event.pump()
        if not pad.attached():
            raise CellError("Gamepad disconnected. Ending custom jogging.")
        b = pad.get_button
        buttons = {key for key in (pygame.CONTROLLER_BUTTON_A, pygame.CONTROLLER_BUTTON_B)
                   if b(key)}
        pressed = buttons - self.previous
        self.previous = buttons
        rt = axis(pad, pygame.CONTROLLER_AXIS_TRIGGERRIGHT)
        lt = axis(pad, pygame.CONTROLLER_AXIS_TRIGGERLEFT)
        yaw = float(b(pygame.CONTROLLER_BUTTON_RIGHTSTICK))
        if b(pygame.CONTROLLER_BUTTON_LEFTSHOULDER):
            yaw = -yaw
        motion = np.array([-axis(pad, pygame.CONTROLLER_AXIS_LEFTY),
                           -axis(pad, pygame.CONTROLLER_AXIS_LEFTX), rt - lt,
                           -axis(pad, pygame.CONTROLLER_AXIS_RIGHTX),
                           axis(pad, pygame.CONTROLLER_AXIS_RIGHTY), yaw])
        if not self.neutral_seen:
            self.neutral_seen = not (buttons or rt or lt or motion.any())
            if self.neutral_seen:
                print("Custom jogging active. Sticks and triggers move immediately.")
            return dict(quit=False, close=False, open=False, twist=np.zeros(6))

        if pygame.CONTROLLER_BUTTON_A in pressed:
            self.fast = not self.fast
            print("Jog speed:", "fast" if self.fast else "slow")
        toggle = pygame.CONTROLLER_BUTTON_B in pressed
        if toggle:
            self.closed = not self.closed
        motion[:3] *= 0.10 if self.fast else 0.03
        motion[3:] *= np.deg2rad(30 if self.fast else 10)
        return dict(quit=False, close=toggle and self.closed,
                    open=toggle and not self.closed, twist=motion)


def probe(pad):
    print("Probe mode: nothing moves. Ctrl-C to quit.")
    while True:
        s = read_inputs(pad)
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items() if k != "cmd"},
              [round(c, 2) for c in s["cmd"]], end="\r")
        time.sleep(0.05)


class Gripper:
    """Gripper calls block until the jaws stop, so they run on their own thread and connection."""

    def __init__(self, host, token):
        self.cell = Cell(host, token)
        self._worker = None

    def _run(self, fn):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            print("\ngripper:", e)

    def send(self, close):
        if self._worker is not None and self._worker.is_alive():
            return False
        fn = self.cell.gripper_close if close else self.cell.gripper_open
        self._worker = threading.Thread(target=self._run, args=(fn,), daemon=True)
        self._worker.start()
        return True

    def finish_recorded_command(self):
        if self._worker is not None:
            self._worker.join(timeout=5.0)
            if self._worker.is_alive():
                print("Gripper command still pending. Its final state may be missing from the recording.",
                      file=sys.stderr)


class ArmWatcher:
    """Reads the arm's real position on its own thread and connection, so the servo loop never waits for it."""

    def __init__(self, host, token, position):
        self.cell = Cell(host, token)
        self.position = list(position)
        self.stop = False
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self.stop:
            try:
                self.position = list(self.cell.state()["position"])
            except Exception:  # noqa: BLE001
                time.sleep(0.1)


def latency(host, token, n=30):
    """Round trip of a state() call to the cell: the network part of the lag. Nothing moves."""
    cell = Cell(host, token)
    cell.state()
    ms = []
    for _ in range(n):
        t = time.perf_counter()
        cell.state()
        ms.append((time.perf_counter() - t) * 1000)
    ms.sort()
    print(f"state() round trip over {n} calls: median {ms[n // 2]:.0f} ms, "
          f"best {ms[0]:.0f} ms, worst {ms[-1]:.0f} ms")


def fit_tool_offset(state):
    """flange -> TCP, from the cell's joint angles and tcp_pose (whatever tool the cell is set up with)."""
    q, pose = state["position"], list(state.get("tcp_pose") or [])
    if len(pose) == 7:      # [x, y, z, qx, qy, qz, qw]
        return kin.tool_offset(q, pose)
    if len(pose) == 6:      # [x, y, z, rx, ry, rz] (rotation vector, as on the pendant)
        rv = np.array(pose[3:6], dtype=float)
        ang = np.linalg.norm(rv)
        T = np.eye(4)
        if ang > 1e-9:
            k = rv / ang
            K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            T[:3, :3] = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
        T[:3, 3] = pose[:3]
        return np.linalg.inv(kin.flange(q)) @ T
    print("No tcp_pose from the cell: TCP mode turns about the flange.")
    return np.eye(4)


def tcp_velocity(s):
    """Stick commands -> tool twist [vx vy vz wx wy wz] in the base frame, laid out like the pendant's arrows."""
    c = s["cmd"]   # c0 left stick left+, c1 left stick up+, c2 right stick up+, c3 right stick right+,
    #                c4 d-pad right+, c5 RT+ / LT-
    lin = LIN_FAST if s["fast"] else LIN_SLOW
    ang = ANG_FAST if s["fast"] else ANG_SLOW
    return np.array([-c[1] * lin, -c[0] * lin, c[5] * lin, -c[3] * ang, -c[2] * ang, -c[4] * ang])


def tcp_to_joints(q, offset, twist):
    """Joint velocities that give the tool this twist; slowed near singularities, capped per joint, and with no
    downward motion once the tool tip is at Z_MIN."""
    if not twist.any():
        return np.zeros(6)
    if twist[2] < 0 and kin.tcp(q, offset)[2, 3] <= Z_MIN:
        twist = twist.copy()
        twist[2] = 0.0
    qd, sigma = kin.dls_step(q, offset, twist)
    if sigma < SINGULAR:
        qd *= sigma / SINGULAR
    peak = np.abs(qd).max()
    if peak > JOINT_MAX:
        qd *= JOINT_MAX / peak
    return qd


def teleop(pad, host, token, *, controls=None, recording: AbstractContextManager[str] | None = None):
    cell = Cell(host, token)
    caps = cell.capabilities()
    if "servo" not in caps["commands"]:
        raise SystemExit("This cell does not offer servo.")
    state = cell.state()
    if state["mode"] != "ready":
        raise SystemExit(f"Robot mode is {state['mode']!r}, not 'ready' (see docs/cell-setup.md).")

    session = recording if recording is not None else nullcontext()
    with session:
        # Recorder startup can take several seconds. Refresh the servo's starting pose afterwards.
        if recording is not None:
            state = cell.state()
            if state["mode"] != "ready":
                raise SystemExit(f"Robot mode changed to {state['mode']!r} during recorder startup.")
        run_servo(pad, cell, host, token, state, recording=recording is not None, controls=controls)


def run_servo(pad, cell, host, token, state, *, recording, controls=None):
    offset = fit_tool_offset(state)
    grip = Gripper(host, token)
    arm = ArmWatcher(host, token, state["position"])
    q = list(state["position"])   # where the arm is commanded to be *now*
    tcp_mode, mode_was = True, 0
    print(f"Tool tip {np.round(kin.tcp(q, offset)[:3, 3] * 1000)} mm in the base frame.")
    if controls is None:
        print("Servo starting in TCP mode. Hold LB to move, Y switches TCP/joint mode, Start quits.")
    else:
        print("Release sticks, triggers and buttons. No deadman. A speed, B gripper. Press Enter on the laptop to finish.")
    stop_servo = True
    try:
        try:
            cell.servo_start()
        except CellError as exc:
            stop_servo = isinstance(exc, NoAnswer) and not isinstance(exc, Unreachable)
            raise
        last = time.monotonic()
        while True:
            now = time.monotonic()
            dt, last = min(now - last, 0.1), now
            if controls is not None and select.select([sys.stdin], [], [], 0)[0]:
                input()
                break
            s = controls.read(pad) if controls is not None else read_inputs(pad)
            if s["quit"]:
                break
            if s["close"] or s["open"]:
                accepted = grip.send(close=s["close"])
                if controls is not None and not accepted:
                    controls.closed = not controls.closed
                    print("Gripper still busy. Press again when stationary.")
            if s.get("mode") and not mode_was:
                tcp_mode = not tcp_mode
                print("\nmode:", "TCP" if tcp_mode else "joint")
            mode_was = s.get("mode")

            if controls is not None:
                v = list(tcp_to_joints(np.array(q), offset, s["twist"]))
            elif not s["deadman"]:
                v = [0.0] * 6
            elif tcp_mode:
                v = list(tcp_to_joints(np.array(q), offset, tcp_velocity(s)))
            else:
                speed = FAST if s["fast"] else SLOW
                v = [c * speed for c in s["cmd"]]
            actual = arm.position
            clamp = lambda p: [max(a - MAX_LEAD, min(a + MAX_LEAD, x)) for a, x in zip(actual, p)]  # noqa: E731
            q = clamp([qj + vj * dt for qj, vj in zip(q, v)])

            if any(v):
                # the current velocity carried a short way ahead: the arm moves at once, at the commanded speed
                times = [STEP * k for k in range(1, int(HORIZON / STEP) + 1)]
                points = [clamp([qj + vj * t for qj, vj in zip(q, v)]) for t in times]
            else:
                # released: hold where the command is now (the arm stops within its ~0.1 s tracking delay)
                times, points = [STEP], [q]
            try:
                cell.servo(times, points)
            except Exception as e:  # noqa: BLE001  (a refused batch, e.g. a joint limit: the last one runs on)
                if controls is not None:
                    raise
                print("\nrefused:", e)
                q = list(arm.position)
            time.sleep(max(0.0, DT - (time.monotonic() - now)))
    finally:
        arm.stop = True
        if stop_servo:
            try:
                cell.servo_stop()
            except Exception:  # noqa: BLE001
                cell.stop()
            print("\nServo stopped.")
        if recording:
            grip.finish_recorded_command()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("CELL_HOST", DEFAULT_HOST))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--probe", action="store_true", help="show the pad's inputs; nothing moves")
    mode.add_argument("--latency", action="store_true", help="measure the network round trip; nothing moves")
    mode.add_argument("--record", metavar="TASK", type=episode_task,
                      help="record one episode while driving, then keep it for upload")
    args = ap.parse_args(argv)

    try:
        if args.probe:
            probe(open_pad())
            return 0
        try:
            token = read_cell_token()
        except ValueError as exc:
            ap.error(str(exc))
        if args.latency:
            latency(args.host, token)
            return 0

        pad = open_pad()
        recording = None
        if args.record is not None:
            recording = EpisodeRecorder(Cell(args.host, token)).recording(args.record)
        teleop(pad, args.host, token, recording=recording)
    except KeyboardInterrupt:
        return 130
    except CellError as exc:
        print(f"Cell error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
