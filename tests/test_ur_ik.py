"""Offline checks of the UR3 inverse kinematics (no robot, no network): python -m pytest tests/test_ur_ik.py"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import ur_ik as ik  # noqa: E402
import ur_kinematics as kin  # noqa: E402

OFFSET = ik.tool_z_offset(0.1773)  # the sim twin's tool length; any rigid offset must work
HOME = np.array([-1.4977582136737269, -1.6436947027789515, -1.190376106892721, -1.8033879438983362, 1.577185034751892, -0.07400256792177373])


def test_every_solution_reproduces_the_pose():
    rng = np.random.default_rng(0)
    n_total = 0
    for _ in range(300):
        q = rng.uniform(-np.pi, np.pi, 6)
        if abs(np.sin(q[4])) < 0.05:  # skip the wrist singularity, tested on its own
            continue
        T = kin.tcp(q, OFFSET)
        sols = ik.ik_tcp(T, OFFSET)
        assert sols, "a reachable pose must have a solution"
        for s in sols:
            assert np.allclose(kin.tcp(s, OFFSET), T, atol=1e-6)
        assert any(np.allclose(ik.wrap_pi(s - q), 0, atol=1e-5) for s in sols), "the generating joints are among the solutions"
        n_total += len(sols)
    assert n_total > 300 * 4  # typically 8 per pose


def test_unreachable_pose_gives_no_solution():
    T = ik.tool_down_T([1.5, 0.0, 0.2])
    assert ik.ik_tcp(T, OFFSET) == []
    with pytest.raises(ik.IKError):
        ik.solve(T, OFFSET, HOME)


def test_select_prefers_nearest_branch_and_respects_limits():
    T = kin.tcp(HOME, OFFSET)
    q = ik.solve(T, OFFSET, HOME)
    assert np.allclose(q, HOME, atol=1e-6)
    # a seed that is 2 pi away on joint 6 gets the equivalent angle next to it, within +-2 pi
    seed = HOME.copy()
    seed[5] += 2 * np.pi - 0.1
    q2 = ik.solve(T, OFFSET, seed)
    assert abs(q2[5] - seed[5]) < 0.2
    # tight limits that exclude every solution -> IKError
    with pytest.raises(ik.IKError):
        ik.solve(T, OFFSET, HOME, jmin=HOME + 0.5, jmax=HOME + 0.6)


def test_tool_down_points_down():
    for yaw in (-2.0, 0.0, 1.3):
        T = ik.tool_down_T([0.3, -0.2, 0.2], yaw)
        assert np.allclose(T[:3, 2], [0, 0, -1])
        assert abs(np.linalg.det(T[:3, :3]) - 1) < 1e-9
        assert abs(ik.tool_yaw(T) - yaw) < 1e-9 or abs(abs(ik.tool_yaw(T) - yaw) - 2 * np.pi) < 1e-9


def test_quaternion_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(50):
        q = rng.uniform(-np.pi, np.pi, 6)
        T = kin.tcp(q, OFFSET)
        pose = ik.T_to_pose(T)
        assert np.allclose(kin.pose_to_T(pose), T, atol=1e-9)


def test_straight_line_down_is_straight_and_smooth():
    T0 = kin.tcp(HOME, OFFSET)
    goal = T0.copy()
    goal[2, 3] -= 0.10
    path = ik.plan_line(HOME, goal, OFFSET)
    pts = ik.sample_path_cartesian(path, OFFSET)
    assert len(path) >= 10
    assert np.allclose(pts[0], T0[:3, 3], atol=1e-9) and np.allclose(pts[-1], goal[:3, 3], atol=1e-6)
    assert np.max(np.abs(pts[:, :2] - T0[:2, 3])) < 1e-6  # no sideways drift
    assert np.max(np.abs(np.diff(path, axis=0))) < 0.15  # no jumps
    assert np.allclose(kin.tcp(path[-1], OFFSET)[:3, :3], T0[:3, :3], atol=1e-6)  # orientation unchanged


def test_line_with_rotation_reaches_goal_orientation():
    T0 = kin.tcp(HOME, OFFSET)
    goal = T0.copy()
    goal[:3, :3] = T0[:3, :3] @ ik.rotvec_to_R([0, 0, 0.6])  # turn the tool about its own axis
    path = ik.plan_line(HOME, goal, OFFSET)
    assert np.allclose(kin.tcp(path[-1], OFFSET), goal, atol=1e-6)


def test_line_that_leaves_the_workspace_is_refused():
    goal = kin.tcp(HOME, OFFSET).copy()
    goal[0, 3] += 1.0
    with pytest.raises(ik.IKError):
        ik.plan_line(HOME, goal, OFFSET)


def test_path_duration_respects_speed_limit():
    path = [HOME, HOME + 0.1, HOME + 0.3]
    t = ik.path_duration(path, max_speed=0.2)
    assert t[0] == 0 and abs(t[1] - 0.5) < 1e-9 and abs(t[2] - 1.5) < 1e-9
