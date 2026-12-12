"""Offline checks of the simulator-free scene logic: python -m pytest tests  (or python tests/test_sim_scene_logic.py)"""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import sim_scene_logic as sl  # noqa: E402

LAYOUT = json.loads((ROOT / "config" / "sim_layout.json").read_text())
SIZE = np.array([0.06, 0.0465, 0.0051])


def meta(n=20):
    return [{"name": f"block_{i:02d}", "color": "blue", "size_m": SIZE.tolist()} for i in range(n)]


def flat_pose(x, y, yaw=0.0, z=0.0145):
    q = sl.R_to_quat_xyzw(sl.Rz(yaw))
    return np.array([x, y, z, *q])


# ---------------------------------------------------------------- geometry primitives
def test_quat_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        R = sl.Rz(rng.uniform(-3, 3)) @ sl.Rx(rng.uniform(-3, 3)) @ sl.Ry(rng.uniform(-3, 3))
        assert np.allclose(sl.quat_xyzw_to_R(sl.R_to_quat_xyzw(R)), R, atol=1e-9)


def test_obb_overlap_basic_cases():
    box = (np.zeros(3), np.eye(3), np.array([0.1, 0.1, 0.1]))
    far = (np.array([0.3, 0, 0]), np.eye(3), np.array([0.1, 0.1, 0.1]))
    near = (np.array([0.15, 0, 0]), np.eye(3), np.array([0.1, 0.1, 0.1]))
    assert not sl.obb_overlap(box, far)
    assert sl.obb_overlap(box, near)
    # touching boxes 5 mm apart: clear without a margin, overlapping with a 10 mm margin
    gap = (np.array([0.205, 0, 0]), np.eye(3), np.array([0.1, 0.1, 0.1]))
    assert not sl.obb_overlap(box, gap)
    assert sl.obb_overlap(box, gap, margin=0.01)
    # a thin plate rotated 45 degrees only reaches its corner into the box
    plate = (np.array([0.16, 0, 0]), sl.Rz(math.pi / 4), np.array([0.1, 0.005, 0.1]))
    assert sl.obb_overlap(box, plate)
    plate_far = (np.array([0.30, 0, 0]), sl.Rz(math.pi / 4), np.array([0.1, 0.005, 0.1]))
    assert not sl.obb_overlap(box, plate_far)


# ---------------------------------------------------------------- 1. box poses
def test_box_poses_vary_and_stay_apart():
    rng = np.random.default_rng(1)
    seen = []
    for _ in range(60):
        poses = sl.sample_box_poses(LAYOUT, rng)
        seen.append(poses["source_crate"])
        nominal = sl.nominal_box_poses(LAYOUT)
        for name, (x, y, yaw) in poses.items():
            pj = LAYOUT["randomization"]["box_pos_jitter_m"][name]
            yj = math.radians(LAYOUT["randomization"]["box_yaw_jitter_deg"][name])
            assert abs(x - nominal[name][0]) <= pj + 1e-9 and abs(y - nominal[name][1]) <= pj + 1e-9
            assert abs(yaw) <= yj + 1e-9
        # the bins really do not touch
        fp = {
            n: (
                np.array([poses[n][0], poses[n][1], 0.0]),
                sl.Rz(poses[n][2]),
                np.array([*sl.bin_footprint_half(LAYOUT[n], n == "source_crate"), 0.01]),
            )
            for n in sl.BIN_NAMES
        }
        names = list(sl.BIN_NAMES)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                assert not sl.obb_overlap(fp[a], fp[b])
    xs = np.array([p[0] for p in seen])
    yaws = np.array([p[2] for p in seen])
    assert xs.std() > 0.002 and yaws.std() > math.radians(1.5)


# ---------------------------------------------------------------- 2. jumble
def test_drop_poses_are_inside_the_crate_and_vary():
    rng = np.random.default_rng(2)
    crate_pose = (0.365, -0.240, math.radians(4))
    bm = meta()
    a = sl.sample_drop_poses(LAYOUT, crate_pose, bm, rng)
    b = sl.sample_drop_poses(LAYOUT, crate_pose, bm, rng)
    assert a.shape == (20, 7) and not np.allclose(a, b)
    ok, why = sl.pile_is_valid(LAYOUT, crate_pose, a, bm)
    assert ok, why
    # the release heights are layered: a real pile needs more than one level
    assert np.ptp(a[:, 2]) > 0.03


def test_pile_validation_catches_an_escaped_block():
    bm = meta()
    rng = np.random.default_rng(3)
    crate_pose = (0.36, -0.245, 0.0)
    p = sl.sample_drop_poses(LAYOUT, crate_pose, bm, rng)
    p[5, 0] += 0.5  # flew out of the crate
    ok, why = sl.pile_is_valid(LAYOUT, crate_pose, p, bm)
    assert not ok and "block_05" in why


# ---------------------------------------------------------------- 3. grasp clearance
def crate_walls(pose=(0.36, -0.245, 0.0)):
    return sl.bin_obstacles(LAYOUT["source_crate"], pose, with_rim=True)


def clearance(poses, idx=0, yaw_ref=math.atan2(-0.948, -0.314)):
    sizes = np.tile(SIZE, (len(poses), 1))
    gy = sl.grasp_yaw_for(poses[idx], yaw_ref)
    pre_z, grasp_z = sl.grasp_heights(poses[idx], math.hypot(*poses[idx][:2]))
    return sl.check_grasp_clearance(idx, poses, sizes, crate_walls(), gy, pre_z, grasp_z, LAYOUT["grasp"])


def test_lone_block_in_the_middle_is_graspable():
    ok, why = clearance(np.array([flat_pose(0.36, -0.245, 0.4)]))
    assert ok, why


def test_neighbour_inside_the_finger_corridor_blocks_the_grasp():
    tgt = flat_pose(0.36, -0.245, 0.0)
    # tool +x follows the long edge (here world x), fingers open along world y: a block 30 mm to the side is in the way
    side = flat_pose(0.36, -0.245 + 0.030, 0.0, z=0.0145)
    ok, why = clearance(np.array([tgt, side]))
    assert not ok, "a block between the open fingers must reject the grasp"


def test_neighbour_far_away_does_not_matter():
    tgt = flat_pose(0.36, -0.245, 0.0)
    far = flat_pose(0.36, -0.245 + 0.15, 0.0)
    ok, why = clearance(np.array([tgt, far]))
    assert ok, why


def test_block_hard_against_the_wall_is_rejected():
    ok, _ = clearance(np.array([flat_pose(0.36 + 0.105, -0.245, math.pi / 2)]))
    assert not ok


def test_tilted_block_is_rejected():
    p = flat_pose(0.36, -0.245, 0.0)
    p[3:] = sl.R_to_quat_xyzw(sl.Ry(math.radians(35)))
    ok, why = clearance(np.array([p]))
    assert not ok and "tilted" in why


def test_length_pinch_turns_the_gripper_a_quarter_turn_and_can_unblock_a_grasp():
    tgt = flat_pose(0.36, -0.245, 0.0)
    side = flat_pose(0.36, -0.245 + 0.060, 0.0)  # blocks the width pinch (fingers open along world y)
    poses = np.array([tgt, side])
    sizes = np.tile(SIZE, (2, 1))
    walls = crate_walls()
    yw = sl.grasp_yaw_for(tgt, 0.0, "width")
    yl = sl.grasp_yaw_for(tgt, 0.0, "length")
    assert abs(abs(sl.wrap_pi(yl - yw)) - math.pi / 2) < 1e-6
    pre_z, grasp_z = sl.grasp_heights(tgt, 0.43)
    ok_w, _ = sl.check_grasp_clearance(0, poses, sizes, walls, yw, pre_z, grasp_z, LAYOUT["grasp"], "width")
    ok_l, why = sl.check_grasp_clearance(0, poses, sizes, walls, yl, pre_z, grasp_z, LAYOUT["grasp"], "length")
    assert not ok_w and ok_l, why


# ---------------------------------------------------------------- 4. target rule
def test_target_rule_is_nearest_to_start_and_deterministic():
    poses = np.array([flat_pose(0.45, -0.30), flat_pose(0.37, -0.25), flat_pose(0.30, -0.40), flat_pose(0.37, -0.25)])
    ranked = sl.rank_candidates([0, 1, 2, 3], poses, (0.36, -0.245))
    assert ranked[:2] == [1, 3]  # equal distance -> lower index first
    assert ranked == sl.rank_candidates([3, 2, 1, 0], poses, (0.36, -0.245))


# ---------------------------------------------------------------- 5. quality check
def good_qc(**over):
    kw = dict(
        target_color="blue",
        lifted_color="blue",
        lift_dz=0.17,
        block_end_z=0.19,
        bystander_max_move=0.003,
        joint_track_err=0.02,
        block_in_hand_offset=np.array([0.001, 0.001, 0.002]),
        n_frames=90,
        finite=True,
    )
    kw.update(over)
    return sl.episode_qc(LAYOUT["qc"], **kw)


def test_qc_accepts_a_good_episode():
    r = good_qc()
    assert r["ok"] and not r["failures"]


def test_qc_rejects_each_failure_mode():
    assert not good_qc(lifted_color="black")["ok"]
    assert not good_qc(lift_dz=0.02)["ok"]
    assert not good_qc(block_end_z=0.05)["ok"]
    assert not good_qc(bystander_max_move=0.05)["ok"]
    assert not good_qc(joint_track_err=0.3)["ok"]
    assert not good_qc(block_in_hand_offset=None)["ok"]
    assert not good_qc(block_in_hand_offset=np.array([0.03, 0.0, 0.0]))["ok"]
    assert not good_qc(finite=False)["ok"]
    assert not good_qc(n_frames=10)["ok"]


if __name__ == "__main__":
    import traceback

    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception:
                failed += 1
                print(f"FAIL {name}")
                traceback.print_exc()
    sys.exit(1 if failed else 0)
