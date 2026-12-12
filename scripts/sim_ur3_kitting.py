#!/usr/bin/env python3
"""Generate simulated UR3 switchgear kitting episodes in Isaac Sim 6.2 / Isaac Lab 3.0.

Spawns the UR3 arm (aligned 1:1 with `scripts/ur_kinematics.py`), animated parallel gripper
visuals, table, 3 open-top bins (source crate, kit bin, reject bin), and 20 rigid terminal
blocks (10 blue, 8 black, 2 beige), plus overhead (`cam2`) and wrist (`cam1`) RTX cameras.

Exports raw 15 Hz rollout folders compatible with `scripts/lerobot_export.py convert-npz`:
  <out>/ep_XXXX/
    steps.npz       -> joints (T, 6) rad, gripper (T,) [0..1], timestamps (T,)
    meta.json       -> {"task": "...", "fps": 15, "source": "isaac_sim", "target_color": "..."}
    cam_overhead/   -> 000000.jpg ...
    cam_wrist/      -> 000000.jpg ...

Run inside Brev container `vscode` from `/workspace/isaaclab`:
  uv run isaaclab -p /workspace/forgis-hackathon-ur3e/scripts/sim_ur3_kitting.py --num-episodes 3
  uv run isaaclab -p /workspace/forgis-hackathon-ur3e/scripts/sim_ur3_kitting.py --num-episodes 3 --viz kit --livestream 2
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LAYOUT = REPO_ROOT / "config" / "sim_layout.json"
DEFAULT_OUT = REPO_ROOT / "sim_rollouts"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Isaac Sim UR3 kitting episodes for GR00T N1.7.")
    parser.add_argument("--num-episodes", type=int, default=3, help="Number of episodes to generate.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory for rollout folders.")
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT, help="Path to sim_layout.json.")
    parser.add_argument("--fps", type=int, default=15, help="Recording rate (Hz); must match cell_api (15).")
    parser.add_argument("--colors", nargs="+", default=["blue", "black", "beige"], help="Colors to cycle/sample.")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed.")
    parser.add_argument("--save-debug-frames", action="store_true", help="Print frame stats per episode.")
    add_launcher_args(parser)
    args = parser.parse_args()
    # Always enable RTX camera rendering (headless and streamed Kit modes).
    args.enable_cameras = True
    return args


args_cli = _parse_args()

# Imports below must follow Isaac Lab's CLI setup; `pxr` must wait until inside launch_simulation.
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab.utils import configclass, instantiate  # noqa: E402
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR  # noqa: E402
from isaaclab_physx.renderers import IsaacRtxRendererCfg  # noqa: E402
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import ur_kinematics as uk  # noqa: E402

JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
# Safe interior bounds matching UR3_1 gateway joint limits (deg -> rad)
J_MIN_RAD = np.radians([-175.0, -175.0, -155.0, -175.0, 5.0, -175.0])
J_MAX_RAD = np.radians([175.0, -5.0, -5.0, -10.0, 175.0, 175.0])


def _R_to_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to unit quaternion [x, y, z, w]."""
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    return q / np.linalg.norm(q)


def _T_to_pose7(T: np.ndarray) -> np.ndarray:
    return np.concatenate([T[:3, 3], _R_to_xyzw(T[:3, :3])])


def _pose7_to_T(pose7: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = uk.quat_to_R(*pose7[3:7])
    T[:3, 3] = pose7[:3]
    return T


def _yaw_to_xyzw(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))


def _tool_down_R(yaw: float) -> np.ndarray:
    """Top-down gripper rotation matrix: tool +Z points straight down, +X at `yaw`."""
    tx = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    tz = np.array([0.0, 0.0, -1.0])
    ty = np.cross(tz, tx)
    return np.column_stack([tx, ty, tz])


def _solve_ik(
    q_init: np.ndarray,
    offset: np.ndarray,
    target_pos: np.ndarray,
    target_R: np.ndarray,
    max_iters: int = 80,
) -> tuple[np.ndarray, float, float]:
    """Damped least-squares IK warm-started from `q_init` within UR3 gateway limits."""
    q = np.clip(np.asarray(q_init, dtype=np.float64), J_MIN_RAD, J_MAX_RAD)
    min_sigma = math.inf
    for _ in range(max_iters):
        T = uk.tcp(q, offset)
        dp = target_pos - T[:3, 3]
        drot = uk.rotvec(target_R @ T[:3, :3].T)
        if np.linalg.norm(dp) < 5e-4 and np.linalg.norm(drot) < 5e-3:
            break
        err = np.concatenate([dp, drot])
        dq, sigma = uk.dls_step(q, offset, 0.6 * err, damping=0.04)
        min_sigma = min(min_sigma, sigma)
        dq = np.clip(dq, -0.25, 0.25)
        q = np.clip(q + dq, J_MIN_RAD, J_MAX_RAD)
    T_final = uk.tcp(q, offset)
    pos_err = float(np.linalg.norm(target_pos - T_final[:3, 3]))
    return q, pos_err, min_sigma


def _interp_segment(q0: np.ndarray, q1: np.ndarray, g0: float, g1: float, steps: int) -> list[tuple[np.ndarray, float]]:
    """Cosine-eased trajectory segment from (q0, g0) to (q1, g1)."""
    out = []
    for k in range(1, steps + 1):
        s = 0.5 * (1.0 - math.cos(math.pi * k / steps))
        out.append(((1.0 - s) * q0 + s * q1, (1.0 - s) * g0 + s * g1))
    return out


def _build_block_cfgs(layout: dict) -> tuple[dict[str, RigidObjectCfg], list[tuple[str, str]]]:
    """Build 20 RigidObjectCfg entries (blue/black/beige) for RigidObjectCollectionCfg."""
    bcfg = layout["blocks"]
    size = tuple(float(v) for v in bcfg["size"])
    colors = bcfg["colors"]
    counts = bcfg["counts"]
    rigid_objects: dict[str, RigidObjectCfg] = {}
    block_meta: list[tuple[str, str]] = []
    idx = 0
    for color_name in ("blue", "black", "beige"):
        count = int(counts.get(color_name, 0))
        rgb = tuple(float(c) for c in colors[color_name])
        for _ in range(count):
            name = f"block_{idx:02d}"
            rigid_objects[name] = RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{name}",
                spawn=sim_utils.CuboidCfg(
                    size=size,
                    rigid_props=PhysxRigidBodyCfg(
                        max_depenetration_velocity=1.0,
                        disable_gravity=False,
                    ),
                    mass_props=sim_utils.MassCfg(mass=0.018),
                    collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=rgb,
                        roughness=0.45,
                        metallic=0.05,
                    ),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, -0.32, 0.05 + idx * 0.005)),
            )
            block_meta.append((name, color_name))
            idx += 1
    return rigid_objects, block_meta


def _spawn_static_cuboid(
    prim_path: str,
    size: tuple[float, float, float],
    pos: tuple[float, float, float],
    color: tuple[float, float, float],
    roughness: float = 0.65,
) -> None:
    cfg = sim_utils.CuboidCfg(
        size=size,
        collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=roughness),
    )
    cfg.func(prim_path, cfg, translation=pos)


def _spawn_bin(prim_prefix: str, spec: dict) -> None:
    """Spawn an open-top static bin (floor + 4 walls) whose outer bottom sits at spec['center'][2]."""
    cx, cy, z0 = (float(v) for v in spec["center"])
    ix, iy, iz = (float(v) for v in spec["inner_size"])
    wt = float(spec["wall_thickness"])
    ft = float(spec["floor_thickness"])
    color = tuple(float(c) for c in spec["color"])

    parts = [
        ("floor", (ix + 2 * wt, iy + 2 * wt, ft), (cx, cy, z0 + 0.5 * ft)),
        ("wall_px", (wt, iy + 2 * wt, iz), (cx + 0.5 * (ix + wt), cy, z0 + 0.5 * iz)),
        ("wall_nx", (wt, iy + 2 * wt, iz), (cx - 0.5 * (ix + wt), cy, z0 + 0.5 * iz)),
        ("wall_py", (ix, wt, iz), (cx, cy + 0.5 * (iy + wt), z0 + 0.5 * iz)),
        ("wall_ny", (ix, wt, iz), (cx, cy - 0.5 * (iy + wt), z0 + 0.5 * iz)),
    ]
    for suffix, size, pos in parts:
        _spawn_static_cuboid(f"{prim_prefix}/{suffix}", size, pos, color, roughness=0.55)


def _spawn_visual_gripper(stage, wrist_prim_path: str, tool_offset_m: float) -> tuple:
    """Attach purely visual Damiao parallel gripper prims under `wrist_3_link`."""
    from pxr import UsdGeom

    grp_root = f"{wrist_prim_path}/gripper"
    UsdGeom.Xform.Define(stage, grp_root)

    palm_cfg = sim_utils.CuboidCfg(
        size=(0.088, 0.044, 0.072),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.14, 0.15, 0.17), roughness=0.4, metallic=0.3),
    )
    palm_cfg.func(f"{grp_root}/palm", palm_cfg, translation=(0.0, 0.0, 0.038))

    finger_h = max(0.06, (tool_offset_m + 0.006) - 0.074)
    finger_z = 0.074 + 0.5 * finger_h
    finger_cfg = sim_utils.CuboidCfg(
        size=(0.010, 0.018, finger_h),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.24, 0.26, 0.30), roughness=0.35, metallic=0.6),
    )
    finger_cfg.func(f"{grp_root}/finger_left", finger_cfg, translation=(-0.047, 0.0, finger_z))
    finger_cfg.func(f"{grp_root}/finger_right", finger_cfg, translation=(0.047, 0.0, finger_z))

    left_prim = stage.GetPrimAtPath(f"{grp_root}/finger_left")
    right_prim = stage.GetPrimAtPath(f"{grp_root}/finger_right")
    return left_prim, right_prim, finger_z


def _set_gripper_visual(left_prim, right_prim, finger_z: float, grip_norm: float) -> None:
    """Update visual finger opening from normalized command `grip_norm` in [0 open .. 1 closed]."""
    from pxr import Gf, UsdGeom

    half_gap = 0.047 - 0.0335 * float(np.clip(grip_norm, 0.0, 1.0))
    UsdGeom.XformCommonAPI(left_prim).SetTranslate(Gf.Vec3d(-half_gap, 0.0, finger_z))
    UsdGeom.XformCommonAPI(right_prim).SetTranslate(Gf.Vec3d(half_gap, 0.0, finger_z))


def _randomize_lighting(stage, rng: np.random.Generator) -> None:
    from pxr import Gf, UsdLux

    dome = stage.GetPrimAtPath("/World/DomeLight")
    if dome.IsValid():
        light = UsdLux.DomeLight(dome)
        light.GetIntensityAttr().Set(float(rng.uniform(650.0, 950.0)))
        tint = rng.uniform(0.92, 1.03, size=3)
        light.GetColorAttr().Set(Gf.Vec3f(float(tint[0]), float(tint[1]), float(tint[2])))
    dist = stage.GetPrimAtPath("/World/DistantLight")
    if dist.IsValid():
        light = UsdLux.DistantLight(dist)
        light.GetIntensityAttr().Set(float(rng.uniform(800.0, 1300.0)))


def _extract_rgb(cam) -> np.ndarray:
    """Return HxWx3 uint8 RGB numpy array from Camera sensor."""
    raw = cam.data.output["rgb"]
    if hasattr(raw, "torch"):
        raw = raw.torch
    if torch.is_tensor(raw):
        arr = raw[0, ..., :3].detach().cpu().numpy()
    else:
        arr = np.asarray(raw)[0, ..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _sample_block_poses(layout: dict, num_blocks: int, rng: np.random.Generator) -> np.ndarray:
    """Generate non-overlapping randomized poses above the source crate floor."""
    crate = layout["source_crate"]
    cx, cy, z0 = (float(v) for v in crate["center"])
    ix, iy, _ = (float(v) for v in crate["inner_size"])
    ft = float(crate["floor_thickness"])
    bsize = layout["blocks"]["size"]
    bh = float(bsize[2])

    margin_x = 0.032
    margin_y = 0.030
    poses = np.zeros((num_blocks, 7), dtype=np.float32)
    placed_xy: list[tuple[float, float]] = []

    for i in range(num_blocks):
        layer = 0
        chosen = None
        for attempt in range(40):
            x = float(rng.uniform(cx - 0.5 * ix + margin_x, cx + 0.5 * ix - margin_x))
            y = float(rng.uniform(cy - 0.5 * iy + margin_y, cy + 0.5 * iy - margin_y))
            if all(math.hypot(x - px, y - py) > 0.044 for px, py in placed_xy):
                chosen = (x, y)
                break
        if chosen is None:
            layer = 1
            x = float(rng.uniform(cx - 0.5 * ix + margin_x, cx + 0.5 * ix - margin_x))
            y = float(rng.uniform(cy - 0.5 * iy + margin_y, cy + 0.5 * iy - margin_y))
            chosen = (x, y)
        else:
            placed_xy.append(chosen)

        yaw = float(rng.uniform(-math.pi, math.pi))
        z = z0 + ft + 0.5 * bh + 0.012 + layer * (bh + 0.012)
        poses[i, :3] = [chosen[0], chosen[1], z]
        poses[i, 3:] = _yaw_to_xyzw(yaw)
    return poses


def _plan_pick_and_lift(
    q_start: np.ndarray,
    offset: np.ndarray,
    block_pose7: np.ndarray,
    rng: np.random.Generator,
) -> tuple[list[tuple[np.ndarray, float]], float] | None:
    """Plan a joint-space pick-and-lift trajectory for `block_pose7`. Returns (steps, max_err) or None."""
    bx, by, bz = (float(v) for v in block_pose7[:3])
    R_blk = uk.quat_to_R(*block_pose7[3:7])
    block_yaw = math.atan2(R_blk[1, 0], R_blk[0, 0])
    # Align gripper fingers across block's narrow side, keeping wrist_3 near home (-45 deg)
    grasp_yaw = block_yaw + 0.5 * math.pi + float(rng.uniform(-0.06, 0.06))
    R_grasp = _tool_down_R(grasp_yaw)

    pre_pos = np.array([bx, by, bz + 0.115])
    grasp_pos = np.array([bx, by, bz])
    lift_pos = np.array([bx, by, 0.220])
    home_lift_pos = np.array([-0.13, -0.31, 0.240])

    q_pre, err1, sig1 = _solve_ik(q_start, offset, pre_pos, R_grasp)
    q_grasp, err2, sig2 = _solve_ik(q_pre, offset, grasp_pos, R_grasp)
    q_lift, err3, sig3 = _solve_ik(q_grasp, offset, lift_pos, R_grasp)
    q_end, err4, sig4 = _solve_ik(q_lift, offset, home_lift_pos, R_grasp)

    max_err = max(err1, err2, err3, err4)
    min_sig = min(sig1, sig2, sig3, sig4)
    if max_err > 0.010 or min_sig < 0.015:
        return None

    # Build 15 Hz schedule (~73 steps = ~4.9 s)
    traj: list[tuple[np.ndarray, float]] = []
    for _ in range(3):
        traj.append((q_start.copy(), 0.0))
    traj.extend(_interp_segment(q_start, q_pre, 0.0, 0.0, 18))
    traj.extend(_interp_segment(q_pre, q_grasp, 0.0, 0.0, 14))
    traj.extend(_interp_segment(q_grasp, q_grasp, 0.0, 0.85, 10))
    traj.extend(_interp_segment(q_grasp, q_lift, 0.85, 0.85, 16))
    traj.extend(_interp_segment(q_lift, q_end, 0.85, 0.85, 12))
    return traj, max_err


def main() -> int:
    layout = json.loads(Path(args_cli.layout).read_text())
    rng = np.random.default_rng(args_cli.seed)

    q_home = np.radians(layout["home_joints_deg"]).astype(np.float64)
    tool_offset_m = float(layout["tool_offset_m"])
    offset = np.eye(4, dtype=np.float64)
    offset[2, 3] = tool_offset_m

    block_cfgs, block_meta = _build_block_cfgs(layout)

    ov_cfg = layout["cam_overhead"]
    wr_cfg = layout["cam_wrist"]
    tilt_rad = math.radians(float(wr_cfg.get("tilt_deg", 10.0)))
    wr_rot = (-math.sin(0.5 * tilt_rad), 0.0, 0.0, math.cos(0.5 * tilt_rad))

    @configclass
    class KittingSceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(
            prim_path="/World/defaultGroundPlane",
            spawn=sim_utils.GroundPlaneCfg(),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.80)),
        )
        dome_light = AssetBaseCfg(
            prim_path="/World/DomeLight",
            spawn=sim_utils.DomeLightCfg(intensity=800.0, color=(0.95, 0.95, 0.96)),
        )
        distant_light = AssetBaseCfg(
            prim_path="/World/DistantLight",
            spawn=sim_utils.DistantLightCfg(intensity=1050.0, color=(1.0, 0.98, 0.95), angle=1.5),
            init_state=AssetBaseCfg.InitialStateCfg(rot=(0.25, -0.15, 0.0, 0.956)),
        )
        robot: ArticulationCfg = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/UniversalRobots/ur3/ur3.usd",
                variants={"Physics": "PhysX"},
                rigid_props=PhysxRigidBodyCfg(disable_gravity=True, max_depenetration_velocity=5.0),
                articulation_props=[
                    PhysxArticulationCfg(
                        enabled_self_collisions=False,
                        solver_position_iteration_count=16,
                        solver_velocity_iteration_count=2,
                    )
                ],
            ),
            # 180 deg around Z in XYZW aligns wrist_3_link with ur_kinematics.flange(q)
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.0),
                rot=(0.0, 0.0, 1.0, 0.0),
                joint_pos={name: float(val) for name, val in zip(JOINT_NAMES, q_home)},
            ),
            actuators={
                "arm": ImplicitActuatorCfg(
                    joint_names_expr=[".*"],
                    stiffness=1200.0,
                    damping=60.0,
                )
            },
        )
        blocks: RigidObjectCollectionCfg = RigidObjectCollectionCfg(rigid_objects=block_cfgs)
        cam_overhead: CameraCfg = CameraCfg(
            prim_path="{ENV_REGEX_NS}/CamOverhead",
            update_period=0.0,
            height=int(ov_cfg["height"]),
            width=int(ov_cfg["width"]),
            data_types=["rgb"],
            renderer_cfg=IsaacRtxRendererCfg(),
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=float(ov_cfg["focal_length"]),
                focus_distance=1.0,
                horizontal_aperture=20.955,
                clipping_range=(0.05, 20.0),
            ),
        )
        cam_wrist: CameraCfg = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/wrist_3_link/cam_wrist",
            update_period=0.0,
            height=int(wr_cfg["height"]),
            width=int(wr_cfg["width"]),
            data_types=["rgb"],
            renderer_cfg=IsaacRtxRendererCfg(),
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=float(wr_cfg["focal_length"]),
                focus_distance=0.4,
                horizontal_aperture=20.955,
                clipping_range=(0.02, 10.0),
            ),
            offset=CameraCfg.OffsetCfg(
                pos=tuple(float(v) for v in wr_cfg["pos"]),
                rot=wr_rot,
                convention="ros",
            ),
        )

    fps = int(args_cli.fps)
    substeps = 4
    sim_dt = 1.0 / float(fps * substeps)
    sim_cfg = sim_utils.SimulationCfg(dt=sim_dt, render_interval=substeps, device=args_cli.device)

    out_root = Path(args_cli.out)
    out_root.mkdir(parents=True, exist_ok=True)

    with launch_simulation(sim_cfg, args_cli):
        sim = sim_utils.SimulationContext(sim_cfg)
        sim.set_camera_view([0.55, -0.85, 0.70], [-0.05, -0.26, 0.05])

        scene = instantiate(KittingSceneCfg(num_envs=1, env_spacing=3.0))

        # Spawn static table top just below base_link (top surface at z = -0.002 m) and 3 bins
        table_z = float(layout["table_z"])
        _spawn_static_cuboid(
            "/World/Table",
            size=(1.20, 1.00, 0.04),
            pos=(0.0, -0.25, table_z - 0.022),
            color=(0.58, 0.60, 0.62),
            roughness=0.78,
        )
        _spawn_bin("/World/Bins/SourceCrate", layout["source_crate"])
        _spawn_bin("/World/Bins/KitBin", layout["kit_bin"])
        _spawn_bin("/World/Bins/RejectBin", layout["reject_bin"])

        left_finger, right_finger, finger_z = _spawn_visual_gripper(
            sim.stage, "/World/envs/env_0/Robot/wrist_3_link", tool_offset_m
        )

        sim.reset()
        scene.reset()

        robot = scene["robot"]
        blocks = scene["blocks"]
        cam_overhead = scene["cam_overhead"]
        cam_wrist = scene["cam_wrist"]
        env_origin = scene.env_origins[0].cpu().numpy()

        zero_vel_robot = torch.zeros((1, 6), dtype=torch.float32, device=sim.device)
        zero_vel_blocks = torch.zeros((1, len(block_meta), 6), dtype=torch.float32, device=sim.device)
        zero_vel_one = torch.zeros((1, 1, 6), dtype=torch.float32, device=sim.device)

        ov_base_pos = np.array(ov_cfg["pos"], dtype=np.float64)
        ov_base_tgt = np.array(ov_cfg["target"], dtype=np.float64)

        generated = 0
        attempts = 0
        max_attempts = args_cli.num_episodes * 4

        while generated < args_cli.num_episodes and attempts < max_attempts:
            attempts += 1
            target_color = args_cli.colors[generated % len(args_cli.colors)]

            # Randomize lighting & slight overhead camera jitter per episode
            _randomize_lighting(sim.stage, rng)
            jitter_eye = ov_base_pos + env_origin + rng.uniform(-0.008, 0.008, size=3)
            jitter_tgt = ov_base_tgt + env_origin + rng.uniform(-0.006, 0.006, size=3)
            cam_overhead.set_world_poses_from_view(
                torch.tensor(jitter_eye[None, :], dtype=torch.float32, device=sim.device),
                torch.tensor(jitter_tgt[None, :], dtype=torch.float32, device=sim.device),
            )

            # Reset robot to jittered home pose and open gripper
            q_init = np.clip(q_home + rng.uniform(-0.06, 0.06, size=6), J_MIN_RAD, J_MAX_RAD)
            q_init_t = torch.tensor(q_init, dtype=torch.float32, device=sim.device).unsqueeze(0)
            robot.write_joint_position_to_sim_index(position=q_init_t)
            robot.write_joint_velocity_to_sim_index(velocity=zero_vel_robot)
            robot.actuators.target_command.set_position_index(value=q_init_t)

            # Drop 20 blocks into the source crate and settle physics
            init_poses = _sample_block_poses(layout, len(block_meta), rng)
            init_poses[:, :3] += env_origin[None, :]
            blocks.write_body_pose_to_sim_index(
                body_poses=torch.tensor(init_poses, dtype=torch.float32, device=sim.device).unsqueeze(0)
            )
            blocks.write_body_velocity_to_sim_index(body_velocities=zero_vel_blocks)
            _set_gripper_visual(left_finger, right_finger, finger_z, 0.0)
            scene.write_data_to_sim()

            for step_i in range(40):
                robot.actuators.target_command.set_position_index(value=q_init_t)
                scene.write_data_to_sim()
                sim.step(render=(step_i == 39))
                scene.update(sim_dt)

            # Pick a reachable settled block of the target color (prefer top-most / unobstructed)
            settled = blocks.data.body_link_pose_w.torch[0].cpu().numpy().copy()
            settled[:, :3] -= env_origin[None, :]
            candidates = [i for i, (_, c) in enumerate(block_meta) if c == target_color]
            candidates.sort(key=lambda idx: float(settled[idx, 2]), reverse=True)
            top_k = candidates[: min(3, len(candidates))]
            rng.shuffle(top_k)
            candidates = top_k + candidates[len(top_k) :]

            plan_result = None
            target_idx = -1
            for cand in candidates:
                res = _plan_pick_and_lift(q_init, offset, settled[cand], rng)
                if res is not None:
                    plan_result = res
                    target_idx = cand
                    break

            if plan_result is None:
                print(f"[WARN] No reachable {target_color} block on attempt {attempts}; re-sampling scene.")
                continue

            traj, ik_err = plan_result
            ep_dir = out_root / f"ep_{generated:04d}"
            ov_dir = ep_dir / "cam_overhead"
            wr_dir = ep_dir / "cam_wrist"
            ov_dir.mkdir(parents=True, exist_ok=True)
            wr_dir.mkdir(parents=True, exist_ok=True)

            states_j: list[np.ndarray] = []
            states_g: list[float] = []
            rel_T_blk: np.ndarray | None = None

            for frame_idx, (q_cmd, g_cmd) in enumerate(traj):
                q_cmd_t = torch.tensor(q_cmd, dtype=torch.float32, device=sim.device).unsqueeze(0)
                for sub in range(substeps):
                    robot.actuators.target_command.set_position_index(value=q_cmd_t)
                    if g_cmd >= 0.65:
                        q_now = robot.data.joint_pos.torch[0].cpu().numpy()
                        T_tcp_env = uk.tcp(q_now, offset)
                        T_tcp_w = T_tcp_env.copy()
                        T_tcp_w[:3, 3] += env_origin
                        if rel_T_blk is None:
                            blk_now = blocks.data.body_link_pose_w.torch[0, target_idx].cpu().numpy()
                            rel_T_blk = np.linalg.inv(T_tcp_w) @ _pose7_to_T(blk_now)
                        new_blk_pose7 = _T_to_pose7(T_tcp_w @ rel_T_blk)
                        blocks.write_body_pose_to_sim_index(
                            body_poses=torch.tensor(new_blk_pose7, dtype=torch.float32, device=sim.device).view(1, 1, 7),
                            body_ids=[target_idx],
                        )
                        blocks.write_body_velocity_to_sim_index(body_velocities=zero_vel_one, body_ids=[target_idx])

                    is_render = sub == substeps - 1
                    if is_render:
                        _set_gripper_visual(left_finger, right_finger, finger_z, g_cmd)
                    scene.write_data_to_sim()
                    sim.step(render=is_render)
                    scene.update(sim_dt)

                # Sample state + dual RGB cameras at 15 Hz
                q_meas = robot.data.joint_pos.torch[0].detach().cpu().numpy().astype(np.float32)
                states_j.append(q_meas)
                states_g.append(float(g_cmd))

                rgb_ov = _extract_rgb(cam_overhead)
                rgb_wr = _extract_rgb(cam_wrist)
                cv2.imwrite(str(ov_dir / f"{frame_idx:06d}.jpg"), cv2.cvtColor(rgb_ov, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(wr_dir / f"{frame_idx:06d}.jpg"), cv2.cvtColor(rgb_wr, cv2.COLOR_RGB2BGR))

                if args_cli.save_debug_frames and frame_idx in (0, len(traj) - 1):
                    print(
                        f"  ep_{generated:04d} f{frame_idx:03d}: ov_mean={rgb_ov.mean():.1f} wr_mean={rgb_wr.mean():.1f}"
                    )

            joints_arr = np.stack(states_j, axis=0).astype(np.float32)
            grip_arr = np.asarray(states_g, dtype=np.float32)
            timestamps = (np.arange(len(traj), dtype=np.float32) / float(fps)).astype(np.float32)
            task_str = f"pick a {target_color} terminal block and lift it"

            np.savez(ep_dir / "steps.npz", joints=joints_arr, gripper=grip_arr, timestamps=timestamps)
            (ep_dir / "meta.json").write_text(
                json.dumps(
                    {
                        "task": task_str,
                        "fps": fps,
                        "source": "isaac_sim",
                        "target_color": target_color,
                        "target_block": block_meta[target_idx][0],
                        "ik_max_err_m": round(ik_err, 5),
                    },
                    indent=2,
                )
                + "\n"
            )
            print(
                f"[OK] ep_{generated:04d}: {len(traj)} frames @ {fps} Hz | {task_str!r} "
                f"(block={block_meta[target_idx][0]}, ik_err={ik_err * 1000:.2f} mm)"
            )
            generated += 1

    if generated < args_cli.num_episodes:
        print(f"[ERROR] Only generated {generated}/{args_cli.num_episodes} episodes.", file=sys.stderr)
        return 1

    print(f"Done: generated {generated} episode(s) in {out_root}")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
