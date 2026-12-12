"""Offline checks of the teleop maths (no robot, no network): python -m pytest tests  (or python tests/test_teleop_math.py)"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import keyboard_teleop as kt  # noqa: E402
import ur_kinematics as kin  # noqa: E402

# a real sample of the cell (2026-12-12): joints in rad and the tcp_pose the robot reported
Q0 = np.radians([-89.4, -83.9, -88.4, -87.9, 85.0, -45.6])
POSE0 = [-0.1286, -0.3152, 0.1831, 0.39, -0.9159, 0.063, 0.0707]
BOX = (np.array([-0.40, -0.60, 0.02]), np.array([0.20, 0.10, 0.45]))


def make(box=BOX):
    return kt.Teleop(None, Q0, POSE0, box, None)


def test_rotvec_roundtrip():
    for axis, ang in [([0, 0, 1], 0.3), ([1, 0, 0], 1.2), ([1, 1, 0], 3.0), ([0, 1, 0], 3.14159)]:
        axis = np.array(axis, float) / np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
        assert np.allclose(np.linalg.norm(kin.rotvec(R)), ang, atol=1e-3)


def test_forward_kinematics_reproduces_pose():
    t = make()
    assert np.allclose(kin.tcp(Q0, t.offset)[:3, 3], POSE0[:3], atol=1e-9)


def run(t, ticks):
    """Simulate the loop: the arm follows the first points of each batch."""
    worst_speed = 0.0
    for _ in range(ticks):
        times, pts, sigma = t.plan()
        assert sigma > kt.MIN_SIGMA
        steps = np.diff(np.vstack([t.q_cmd] + [np.array(p) for p in pts]), axis=0)
        worst_speed = max(worst_speed, float(np.max(np.abs(steps)) / kt.POINT_DT))
        t.q_cmd = np.array(pts[1])  # 0.1 s later
    return worst_speed


def test_move_reaches_target_slowly():
    t = make()
    start = kin.tcp(t.q_cmd, t.offset)[:3, 3].copy()
    for _ in range(3):
        t.nudge(dp=(1, 0, 0))  # 3 x 5 mm forward
    speed = run(t, 40)
    end = kin.tcp(t.q_cmd, t.offset)[:3, 3]
    assert np.allclose(end - start, [0.015, 0, 0], atol=1e-3), end - start
    assert speed <= kt.MAX_JOINT_SPEED + 1e-6


def test_orientation_is_kept_on_translation():
    t = make()
    R0 = kin.tcp(t.q_cmd, t.offset)[:3, :3]
    t.nudge(dp=(0, 1, 0)); t.nudge(dp=(0, 0, -1))
    run(t, 30)
    assert np.linalg.norm(kin.rotvec(kin.tcp(t.q_cmd, t.offset)[:3, :3] @ R0.T)) < np.radians(0.5)


def test_yaw_turns_about_vertical():
    t = make()
    R0 = kin.tcp(t.q_cmd, t.offset)[:3, :3]
    t.nudge(yaw_deg=2.5)
    run(t, 30)
    rv = kin.rotvec(kin.tcp(t.q_cmd, t.offset)[:3, :3] @ R0.T)
    assert np.allclose(rv, [0, 0, np.radians(2.5)], atol=np.radians(0.3)), np.degrees(rv)


def test_target_stays_in_box_and_close():
    t = make()
    for _ in range(500):
        t.nudge(dp=(0, 0, -1))  # hammer "down" without moving the arm
    assert t.target_p[2] >= BOX[0][2] - 1e-9
    cur = kin.tcp(t.q_cmd, t.offset)[:3, 3]
    assert np.linalg.norm(t.target_p - cur) <= kt.MAX_LEAD_M + 1e-9
    for _ in range(500):
        t.nudge(dp=(1, 1, 1))
    assert np.all(t.target_p <= BOX[1] + 1e-9)


def test_hold_resets_target():
    t = make()
    for _ in range(5):
        t.nudge(dp=(1, 0, 0))
    t.hold()
    assert np.allclose(t.target_p, kin.tcp(t.q_cmd, t.offset)[:3, 3])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
