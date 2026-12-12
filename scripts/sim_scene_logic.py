"""Simulator-free scene logic for the Isaac Sim kitting data generator.

Everything here is plain numpy so it can be unit-tested on a laptop (tests/test_sim_scene_logic.py) and then used
unchanged by scripts/sim_ur3_kitting.py on the GPU box:

  * per-episode randomisation of the three bin poses (source crate, kit bin, reject bin), without overlap
  * a "drop and settle" jumble: where to release the 20 blocks above the crate, and whether the pile that physics
    produced is usable (all blocks inside the crate)
  * a geometric grasp check: do the real OpenArm gripper parts (hand, fingers, motor) collide with a neighbouring
    block or the crate wall on the way down, or when the fingers close?
  * one fixed rule to choose the target block
  * a quality check run on every finished episode

Frames: world = robot base frame (z up, table top at z = 0). Quaternions are xyzw. The "tool frame" has its origin at
the fingertips (the TCP), +z along the approach axis (down at the table), +y along the finger opening axis.
"""

from __future__ import annotations

import math

import numpy as np

# An oriented box: (centre (3,), rotation matrix (3,3) columns = box axes in world, half extents (3,)).
OBB = tuple


# ------------------------------------------------------------------ small rotation helpers
def Rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def Rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def Ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def quat_xyzw_to_R(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def R_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    q = np.array(q, dtype=np.float64)
    return q / np.linalg.norm(q)


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# ------------------------------------------------------------------ oriented-box collision (SAT)
def obb_overlap(a: OBB, b: OBB, margin: float = 0.0) -> bool:
    """True if two oriented boxes overlap (separating-axis test, Ericson's formulation).

    `margin` grows box `a` on every side, so a positive margin demands that much clearance.
    """
    ca, Ra, ha = a
    cb, Rb, hb = b
    ha = np.asarray(ha, dtype=np.float64) + margin
    hb = np.asarray(hb, dtype=np.float64)
    R = Ra.T @ Rb
    t = Ra.T @ (np.asarray(cb, dtype=np.float64) - np.asarray(ca, dtype=np.float64))
    absR = np.abs(R) + 1e-9

    for i in range(3):
        if abs(t[i]) > ha[i] + hb @ absR[i, :]:
            return False
    for j in range(3):
        if abs(t @ R[:, j]) > hb[j] + ha @ absR[:, j]:
            return False
    for i in range(3):
        i1, i2 = (i + 1) % 3, (i + 2) % 3
        for j in range(3):
            j1, j2 = (j + 1) % 3, (j + 2) % 3
            ra = ha[i1] * absR[i2, j] + ha[i2] * absR[i1, j]
            rb = hb[j1] * absR[i, j2] + hb[j2] * absR[i, j1]
            if abs(t[i2] * R[i1, j] - t[i1] * R[i2, j]) > ra + rb:
                return False
    return True


def pose_to_obb(pose7: np.ndarray, size_m) -> OBB:
    return (np.asarray(pose7[:3], dtype=np.float64), quat_xyzw_to_R(pose7[3:7]), 0.5 * np.asarray(size_m, dtype=np.float64))


# ------------------------------------------------------------------ bins
def bin_parts(spec: dict, with_rim: bool = False) -> list[tuple[str, tuple, tuple]]:
    """Static boxes of one bin as (name, size_xyz, centre_xyz) in the BIN frame (origin at the bin's xy centre, z absolute)."""
    z0 = float(spec["center"][2])
    ix, iy, iz = (float(v) for v in spec["inner_size"])
    wt = float(spec["wall_thickness"])
    ft = float(spec["floor_thickness"])
    parts = [
        ("floor", (ix + 2 * wt, iy + 2 * wt, ft), (0.0, 0.0, z0 + 0.5 * ft)),
        ("wall_px", (wt, iy + 2 * wt, iz), (0.5 * (ix + wt), 0.0, z0 + 0.5 * iz)),
        ("wall_nx", (wt, iy + 2 * wt, iz), (-0.5 * (ix + wt), 0.0, z0 + 0.5 * iz)),
        ("wall_py", (ix, wt, iz), (0.0, 0.5 * (iy + wt), z0 + 0.5 * iz)),
        ("wall_ny", (ix, wt, iz), (0.0, -0.5 * (iy + wt), z0 + 0.5 * iz)),
    ]
    if with_rim:
        rw = float(spec.get("rim_width", 0.016))
        rh = float(spec.get("rim_height", 0.014))
        oy = iy + 2 * rw
        rz = z0 + iz - 0.5 * rh
        parts += [
            ("rim_px", (rw, oy, rh), (0.5 * (ix + rw), 0.0, rz)),
            ("rim_nx", (rw, oy, rh), (-0.5 * (ix + rw), 0.0, rz)),
            ("rim_py", (ix, rw, rh), (0.0, 0.5 * (iy + rw), rz)),
            ("rim_ny", (ix, rw, rh), (0.0, -0.5 * (iy + rw), rz)),
        ]
    return parts


def bin_footprint_half(spec: dict, with_rim: bool) -> tuple[float, float]:
    ix, iy, _ = (float(v) for v in spec["inner_size"])
    edge = float(spec.get("rim_width", 0.016)) if with_rim else float(spec["wall_thickness"])
    return 0.5 * ix + edge, 0.5 * iy + edge


def bin_T(pose_xyyaw) -> np.ndarray:
    x, y, yaw = pose_xyyaw
    T = np.eye(4)
    T[:3, :3] = Rz(yaw)
    T[:3, 3] = [x, y, 0.0]
    return T


def bin_obstacles(spec: dict, pose_xyyaw, with_rim: bool, skip_floor: bool = True) -> list[OBB]:
    """World-frame boxes of a bin at `pose_xyyaw` = (x, y, yaw)."""
    T = bin_T(pose_xyyaw)
    out: list[OBB] = []
    for name, size, pos in bin_parts(spec, with_rim):
        if skip_floor and name == "floor":
            continue
        out.append((T[:3, :3] @ np.asarray(pos) + T[:3, 3], T[:3, :3].copy(), 0.5 * np.asarray(size)))
    return out


BIN_NAMES = ("source_crate", "kit_bin", "reject_bin")


def nominal_box_poses(layout: dict) -> dict[str, tuple[float, float, float]]:
    return {n: (float(layout[n]["center"][0]), float(layout[n]["center"][1]), 0.0) for n in BIN_NAMES}


def sample_box_poses(layout: dict, rng: np.random.Generator, tries: int = 300) -> dict[str, tuple[float, float, float]]:
    """Jitter the three bins around their calibrated pose; reject draws where two bins come closer than `box_min_gap_m`."""
    rcfg = layout.get("randomization", {})
    pos_j = rcfg.get("box_pos_jitter_m", {})
    yaw_j = rcfg.get("box_yaw_jitter_deg", {})
    gap = float(rcfg.get("box_min_gap_m", 0.004))
    nominal = nominal_box_poses(layout)

    def footprint(name: str, pose) -> OBB:
        hx, hy = bin_footprint_half(layout[name], with_rim=(name == "source_crate"))
        T = bin_T(pose)
        return (np.array([T[0, 3], T[1, 3], 0.0]), T[:3, :3].copy(), np.array([hx, hy, 0.01]))

    for _ in range(tries):
        poses = {}
        for name in BIN_NAMES:
            x0, y0, _ = nominal[name]
            pj = float(pos_j.get(name, 0.0))
            yj = math.radians(float(yaw_j.get(name, 0.0)))
            poses[name] = (
                x0 + float(rng.uniform(-pj, pj)),
                y0 + float(rng.uniform(-pj, pj)),
                float(rng.uniform(-yj, yj)),
            )
        boxes = {n: footprint(n, poses[n]) for n in BIN_NAMES}
        names = list(BIN_NAMES)
        ok = all(
            not obb_overlap(boxes[a], boxes[b], margin=gap)
            for i, a in enumerate(names)
            for b in names[i + 1 :]
        )
        if ok:
            return poses
    return nominal


# ------------------------------------------------------------------ jumble: drop and settle
def sample_drop_poses(
    layout: dict, crate_pose, block_meta: list[dict], rng: np.random.Generator
) -> np.ndarray:
    """Release poses (N, 7) in WORLD frame for the blocks, a jittered 2-layer grid above the crate floor.

    The blocks overlap a little in the air on purpose: physics pushes them apart and onto each other, which is what
    makes a real jumble (stacked, tilted, some on top of others) instead of a flat scatter.
    """
    jcfg = layout.get("jumble", {})
    cols, rows = (int(v) for v in jcfg.get("grid", [3, 5]))
    layers = int(jcfg.get("layers", 2))
    pitch = float(jcfg.get("layer_pitch_m", 0.04))
    tilt_sigma = math.radians(float(jcfg.get("tilt_deg_sigma", 10.0)))
    margin = float(jcfg.get("wall_margin_m", 0.034))

    crate = layout["source_crate"]
    ix, iy, _ = (float(v) for v in crate["inner_size"])
    ft = float(crate["floor_thickness"])
    z0 = float(crate["center"][2])
    Tc = bin_T(crate_pose)

    slots = [(i, j, l) for l in range(layers) for j in range(rows) for i in range(cols)]
    n = len(block_meta)
    floor_slots = [k for k, sl_ in enumerate(slots) if sl_[2] == 0]
    upper_slots = [k for k, sl_ in enumerate(slots) if sl_[2] > 0]
    n_upper = min(int(round(float(jcfg.get("upper_layer_fraction", 0.25)) * n)), len(upper_slots), max(0, n - 1))
    n_floor = n - n_upper
    if n_floor > len(floor_slots):
        raise ValueError(f"jumble grid has {len(floor_slots)} floor slots but {n_floor} blocks need one")
    # Which blocks end up on the upper layer: random, but colours listed in `upper_bias_colors` (the scarce beige
    # blocks) are three times as likely, so every colour regularly has a free, unobstructed piece to pick.
    bias = set(jcfg.get("upper_bias_colors", []))
    w = np.array([3.0 if m.get("color") in bias else 1.0 for m in block_meta])
    upper_blocks = set(int(i) for i in rng.choice(n, size=n_upper, replace=False, p=w / w.sum())) if n_upper else set()
    floor_perm = [int(k) for k in rng.permutation(floor_slots)[:n_floor]]
    upper_perm = [int(k) for k in rng.permutation(upper_slots)[:n_upper]]
    order = [0] * n
    fi = ui = 0
    for b in range(n):
        if b in upper_blocks:
            order[b] = upper_perm[ui]
            ui += 1
        else:
            order[b] = floor_perm[fi]
            fi += 1

    span_x, span_y = ix - 2 * margin, iy - 2 * margin
    poses = np.zeros((n, 7), dtype=np.float64)
    for b, s_idx in enumerate(order):
        i, j, l = slots[s_idx]
        lx = (-0.5 + (i + 0.5) / cols) * span_x + float(rng.uniform(-0.012, 0.012))
        ly = (-0.5 + (j + 0.5) / rows) * span_y + float(rng.uniform(-0.012, 0.012))
        lz = z0 + ft + 0.012 + l * pitch + float(rng.uniform(0.0, 0.012))
        roll = float(np.clip(rng.normal(0.0, tilt_sigma), -0.45, 0.45))
        pitch_a = float(np.clip(rng.normal(0.0, tilt_sigma), -0.45, 0.45))
        yaw = float(rng.uniform(-math.pi, math.pi))
        flip = Rx(math.pi) if rng.integers(0, 2) else np.eye(3)
        R_local = Rz(yaw) @ Rx(roll) @ Ry(pitch_a) @ flip
        poses[b, :3] = Tc[:3, :3] @ np.array([lx, ly, lz]) + Tc[:3, 3]
        poses[b, 3:] = R_to_quat_xyzw(Tc[:3, :3] @ R_local)
    return poses


def pile_is_valid(layout: dict, crate_pose, poses_w: np.ndarray, block_meta: list[dict]) -> tuple[bool, str]:
    """After settling: every block must lie inside the crate (nothing escaped over the wall or fell through)."""
    crate = layout["source_crate"]
    ix, iy, iz = (float(v) for v in crate["inner_size"])
    ft = float(crate["floor_thickness"])
    z0 = float(crate["center"][2])
    Tc = bin_T(crate_pose)
    inv = np.linalg.inv(Tc)
    for i, m in enumerate(block_meta):
        p = inv @ np.array([*poses_w[i, :3], 1.0])
        if not np.isfinite(p).all():
            return False, f"{m['name']} has a non-finite pose"
        if abs(p[0]) > 0.5 * ix - 0.004 or abs(p[1]) > 0.5 * iy - 0.004:
            return False, f"{m['name']} left the crate footprint"
        if p[2] < z0 + ft - 0.003 or p[2] > z0 + iz:
            return False, f"{m['name']} is not resting inside the crate (z={p[2]:.3f})"
    return True, ""


def block_tilt_deg(pose7: np.ndarray) -> float:
    """Angle between the block's thickness axis (local z) and vertical: 0 = lying flat (either face up)."""
    R = quat_xyzw_to_R(pose7[3:7])
    return math.degrees(math.acos(min(1.0, abs(float(R[2, 2])))))


# ------------------------------------------------------------------ the OpenArm gripper as collision boxes
# Measured from the converted CAD (openarm_gripper.json and slices of the finger mesh), re-expressed in the tool frame
# (origin = fingertips, +z towards the table). The finger tapers: the last 10 mm is only +-11 mm wide and 8 mm thick.
# Each slice: (z_top_hand, z_bottom_hand, x_half, y_in, y_out) with y measured from the finger's closed inner face.
_HAND_TIP_Z = 0.1005
_FINGER_SLICES = [
    (0.0900, 0.1005, 0.0114, 0.0000, 0.0081),
    (0.0800, 0.0900, 0.0142, 0.0000, 0.0126),
    (0.0700, 0.0800, 0.0150, 0.0040, 0.0175),
    (0.0600, 0.0700, 0.0165, 0.0084, 0.0211),
    (0.0500, 0.0600, 0.0221, 0.0111, 0.0247),
    (0.0350, 0.0500, 0.0260, 0.0129, 0.0303),
    (0.0077, 0.0350, 0.0305, 0.0034, 0.0334),
]
_HAND_Z = (-0.1111, -0.0801)
_HAND_HALF_XY = (0.0285, 0.0841)
_MOTOR_Z = (-0.1511, -0.1051)
_MOTOR_HALF_XY = (0.0285, 0.0285)
OPEN_WIDTH_M = 0.0946


def gripper_parts_tool(width_m: float) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(name, centre, half extents) of the gripper in the tool frame with `width_m` between the finger inner faces."""
    parts: list[tuple[str, np.ndarray, np.ndarray]] = []
    for side, sgn in (("left", 1.0), ("right", -1.0)):
        for k, (zh0, zh1, xh, y_in, y_out) in enumerate(_FINGER_SLICES):
            z0, z1 = zh0 - _HAND_TIP_Z, zh1 - _HAND_TIP_Z
            y_mid = 0.5 * width_m + 0.5 * (y_in + y_out)
            parts.append(
                (
                    f"finger_{side}_{k}",
                    np.array([0.0, sgn * y_mid, 0.5 * (z0 + z1)]),
                    np.array([xh, 0.5 * (y_out - y_in), 0.5 * (z1 - z0)]),
                )
            )
    parts.append(("hand", np.array([0.0, 0.0, 0.5 * sum(_HAND_Z)]), np.array([*_HAND_HALF_XY, 0.5 * (_HAND_Z[1] - _HAND_Z[0])])))
    parts.append(("motor", np.array([0.0, 0.0, 0.5 * sum(_MOTOR_Z)]), np.array([*_MOTOR_HALF_XY, 0.5 * (_MOTOR_Z[1] - _MOTOR_Z[0])])))
    return parts


def gripper_obbs(T_tool: np.ndarray, width_m: float) -> list[tuple[str, OBB]]:
    R, p = T_tool[:3, :3], T_tool[:3, 3]
    return [(name, (R @ c + p, R.copy(), h)) for name, c, h in gripper_parts_tool(width_m)]


def corridor_obb(T_tool: np.ndarray, open_width_m: float = OPEN_WIDTH_M) -> OBB:
    """Everything the two fingers sweep while they close from fully open (the space between them)."""
    z0, z1 = _FINGER_SLICES[-1][0] - _HAND_TIP_Z, 0.0
    R, p = T_tool[:3, :3], T_tool[:3, 3]
    c = np.array([0.0, 0.0, 0.5 * (z0 + z1)])
    return (R @ c + p, R.copy(), np.array([0.0305, 0.5 * open_width_m, 0.5 * (z1 - z0)]))


def tool_down_T(pos, yaw: float) -> np.ndarray:
    """Tool frame pointing straight down with +x at `yaw` (same convention as _tool_down_R in the generator)."""
    tx = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    tz = np.array([0.0, 0.0, -1.0])
    ty = np.cross(tz, tx)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([tx, ty, tz])
    T[:3, 3] = pos
    return T


# ------------------------------------------------------------------ grasp planning geometry
def _pinch_axis_yaw(block_pose7: np.ndarray, pinch: str) -> float:
    """World yaw of the block edge the tool +x axis lies along. The fingers open perpendicular to it.

    pinch="width": tool x along the 60 mm long edge, fingers close across the 46.5 mm width (the nominal grasp).
    pinch="length": tool x along the short edge, fingers close across the 60 mm length (fallback when the width
    slots are blocked by neighbours).
    """
    R = quat_xyzw_to_R(block_pose7[3:7])
    long_yaw = math.atan2(R[1, 0], R[0, 0])
    return long_yaw if pinch == "width" else long_yaw + 0.5 * math.pi


def grasp_yaw_for(block_pose7: np.ndarray, yaw_ref: float, pinch: str = "width") -> float:
    """Tool yaw for a top-down grasp, choosing the one of the two equivalent directions closest to `yaw_ref`
    (the start pose) to avoid a needless wrist wind-up."""
    base = _pinch_axis_yaw(block_pose7, pinch)
    a, b = base, base + math.pi
    return wrap_pi(a if abs(wrap_pi(a - yaw_ref)) <= abs(wrap_pi(b - yaw_ref)) else b)


def grasp_heights(block_pose7: np.ndarray, reach_r: float) -> tuple[float, float]:
    """(pre-grasp TCP height, grasp TCP height) for a block resting at `block_pose7`."""
    pre_z = 0.12 if reach_r < 0.44 else 0.095
    grasp_z = max(float(block_pose7[2]) + 0.002, 0.013)
    return pre_z, grasp_z


def check_grasp_clearance(
    target_idx: int,
    poses_w: np.ndarray,
    sizes_m: np.ndarray,
    static_obstacles: list[OBB],
    grasp_yaw: float,
    pre_z: float,
    grasp_z: float,
    gcfg: dict | None = None,
    pinch: str = "width",
    grasp_xy=None,
) -> tuple[bool, str]:
    """Would the real gripper reach this block without hitting anything?

    Checks (with a small safety margin): the whole gripper, fingers open, at several heights from the pre-grasp pose
    down to the grasp pose; then the space swept by the closing fingers at the grasp pose. Every other block and every
    crate wall counts as an obstacle. Returns (ok, why-not).
    """
    gcfg = gcfg or {}
    margin = float(gcfg.get("finger_margin_m", 0.0015))
    max_tilt = float(gcfg.get("max_tilt_deg", 12.0))
    max_misalign = math.radians(float(gcfg.get("max_yaw_misalign_deg", 6.0)))

    tgt = poses_w[target_idx]
    tilt = block_tilt_deg(tgt)
    if tilt > max_tilt:
        return False, f"tilted {tilt:.0f} deg"

    axis_yaw = _pinch_axis_yaw(tgt, pinch)
    mis = abs(wrap_pi(grasp_yaw - axis_yaw))
    mis = min(mis, math.pi - mis)
    if mis > max_misalign:
        return False, f"grasp yaw {math.degrees(mis):.0f} deg off the long edge"

    xy = np.asarray(tgt[:2] if grasp_xy is None else grasp_xy, dtype=np.float64)
    # Broad phase: the gripper (hand plate half-diagonal 89 mm) cannot reach a block further than ~16 cm away.
    other_idx = [
        i for i in range(len(poses_w)) if i != target_idx and np.linalg.norm(poses_w[i, :2] - xy) < 0.16
    ]
    others = [pose_to_obb(poses_w[i], sizes_m[i]) for i in other_idx]
    obstacles = others + list(static_obstacles)
    labels = [f"block_{i:02d}" for i in other_idx] + ["crate wall/rim"] * len(static_obstacles)

    for z in np.linspace(grasp_z, pre_z, 6):
        T = tool_down_T([xy[0], xy[1], float(z)], grasp_yaw)
        for name, box in gripper_obbs(T, OPEN_WIDTH_M):
            for ob, lab in zip(obstacles, labels):
                if obb_overlap(box, ob, margin=margin):
                    return False, f"{name} hits {lab} at z={z:.3f}"

    T = tool_down_T([xy[0], xy[1], grasp_z], grasp_yaw)
    corr = corridor_obb(T)
    for ob in others:
        if obb_overlap(corr, ob, margin=0.0):
            return False, "a neighbouring block sits between the fingers"
    return True, ""


def enumerate_grasps(
    candidates: list[int],
    poses_w: np.ndarray,
    sizes_m: np.ndarray,
    static_obstacles: list[OBB],
    start_xy,
    yaw_ref: float,
    gcfg: dict,
) -> tuple[list[dict], dict[str, int]]:
    """All collision-free grasps among `candidates`, in rule order, plus a tally of why the others were dropped.

    Rule order: blocks nearest to the start point first; for each block the nominal width-pinch at the block centre,
    then the same shifted along the pinched edge (to slip the narrow fingers past a neighbour), then the length-pinch.
    """
    shift_m = float(gcfg.get("shift_m", 0.015))
    shifts = (0.0, shift_m, -shift_m) if shift_m > 0 else (0.0,)
    options: list[dict] = []
    skipped: dict[str, int] = {}
    for cand in rank_candidates(candidates, poses_w, start_xy):
        pre_z, grasp_z = grasp_heights(poses_w[cand], math.hypot(*poses_w[cand][:2]))
        for pinch in ("width", "length"):
            gyaw = grasp_yaw_for(poses_w[cand], yaw_ref, pinch)
            along = 0.5 * float(sizes_m[cand][0 if pinch == "width" else 1])
            tool_x = np.array([math.cos(gyaw), math.sin(gyaw)])
            for sh in shifts:
                sh_eff = float(np.clip(sh, -0.5 * along, 0.5 * along))
                gxy = poses_w[cand, :2] + sh_eff * tool_x
                ok, why = check_grasp_clearance(
                    cand, poses_w, sizes_m, static_obstacles, gyaw, pre_z, grasp_z, gcfg, pinch, grasp_xy=gxy
                )
                if ok:
                    options.append({"block": cand, "pinch": pinch, "shift_m": sh_eff, "yaw": gyaw, "xy": gxy})
                else:
                    key = f"[{pinch}] " + "".join("#" if ch.isdigit() else ch for ch in why)
                    skipped[key] = skipped.get(key, 0) + 1
    return options, skipped


def rank_candidates(candidates: list[int], poses_w: np.ndarray, start_xy) -> list[int]:
    """THE target rule: nearest to the gripper's start point first (ties broken by block index)."""
    start_xy = np.asarray(start_xy, dtype=np.float64)
    return sorted(candidates, key=lambda i: (round(float(np.linalg.norm(poses_w[i, :2] - start_xy)), 6), i))


# ------------------------------------------------------------------ per-episode quality check
def episode_qc(
    qc_cfg: dict,
    *,
    target_color: str,
    lifted_color: str,
    lift_dz: float,
    block_end_z: float,
    bystander_max_move: float,
    joint_track_err: float,
    block_in_hand_offset: np.ndarray | None,
    n_frames: int,
    finite: bool,
) -> dict:
    """Return {"ok": bool, "failures": [...], "metrics": {...}} for one finished episode."""
    min_lift = float(qc_cfg.get("min_lift_m", 0.10))
    min_end_z = float(qc_cfg.get("min_block_end_z_m", 0.14))
    max_bystander = float(qc_cfg.get("max_bystander_move_m", 0.02))
    max_track = float(qc_cfg.get("max_joint_track_err_rad", 0.08))
    max_hand = np.asarray(qc_cfg.get("max_block_offset_in_hand_m", [0.012, 0.012, 0.015]), dtype=np.float64)
    min_frames = int(qc_cfg.get("min_frames", 40))

    failures: list[str] = []
    if not finite:
        failures.append("non-finite values in the recorded states")
    if lifted_color != target_color:
        failures.append(f"lifted a {lifted_color} block, asked for {target_color}")
    if lift_dz < min_lift:
        failures.append(f"block rose only {lift_dz * 1000:.0f} mm (< {min_lift * 1000:.0f})")
    if block_end_z < min_end_z:
        failures.append(f"block ends at z={block_end_z * 1000:.0f} mm (< {min_end_z * 1000:.0f})")
    if bystander_max_move > max_bystander:
        failures.append(f"another block was moved {bystander_max_move * 1000:.0f} mm (> {max_bystander * 1000:.0f})")
    if joint_track_err > max_track:
        failures.append(f"arm lagged its command by {joint_track_err:.3f} rad (> {max_track})")
    if block_in_hand_offset is None:
        failures.append("the grasp never engaged")
    elif np.any(np.abs(block_in_hand_offset) > max_hand):
        off = np.round(np.abs(block_in_hand_offset) * 1000).astype(int).tolist()
        failures.append(f"block not between the fingers (offset mm {off})")
    if n_frames < min_frames:
        failures.append(f"only {n_frames} frames")

    return {
        "ok": not failures,
        "failures": failures,
        "metrics": {
            "lift_dz_m": round(float(lift_dz), 4),
            "block_end_z_m": round(float(block_end_z), 4),
            "bystander_max_move_m": round(float(bystander_max_move), 4),
            "joint_track_err_rad": round(float(joint_track_err), 4),
        },
    }
