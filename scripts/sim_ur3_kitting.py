#!/usr/bin/env python3
"""Generate simulated UR3 switchgear kitting episodes in Isaac Sim 6.2 / Isaac Lab 3.0.

Spawns the UR3 arm (aligned 1:1 with `scripts/ur_kinematics.py`), multi-part Damiao parallel
gripper with wrist camera mount, calibrated table/bins/Jetson/mast cell setup, and 20 rigid
terminal blocks built from the official CAD models (`RS PRO 878-7496` & `Wieland WTN 4`),
plus calibrated overhead (`cam2`) and wrist (`cam1`) RTX cameras.

Exports raw 15 Hz rollout folders compatible with `scripts/lerobot_export.py convert-npz`:
  <out>/ep_XXXX/
    steps.npz       -> joints (T, 6) rad, gripper (T,) [0..1], timestamps (T,)
    meta.json       -> {"task": "...", "fps": 15, "source": "isaac_sim", "target_color": "..."}
    cam_overhead/   -> 000000.jpg ...
    cam_wrist/      -> 000000.jpg ...

Run inside Brev container `vscode` from `/workspace/isaaclab`:
  uv run isaaclab -p /workspace/forgis-hackathon-ur3e/scripts/sim_ur3_kitting.py --pose-check --cam2-full-sensor
  uv run isaaclab -p /workspace/forgis-hackathon-ur3e/scripts/sim_ur3_kitting.py --num-episodes 3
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
    parser.add_argument("--assets-dir", type=Path, default=None, help="Override CAD USD blocks directory.")
    parser.add_argument("--fps", type=int, default=15, help="Recording rate (Hz); must match cell_api (15).")
    parser.add_argument("--colors", nargs="+", default=["blue", "black", "beige"], help="Colors to cycle/sample.")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed.")
    parser.add_argument("--cam2-full-sensor", action="store_true", help="Render cam2 at 640x640 full-sensor FOV.")
    parser.add_argument("--pose-check", action="store_true", help="Render live-cell reference pose and exit.")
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


def _yaw_to_xyzw(yaw: float, flipped: bool = False) -> tuple[float, float, float, float]:
    """Return XYZW quaternion for horizontal yaw, optionally flipped 180 deg around local X."""
    c, s = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    if flipped:
        return (c, s, 0.0, 0.0)
    return (0.0, 0.0, s, c)


def _overhead_cam_xyzw(cam_pos: np.ndarray, target: np.ndarray, roll_rad: float = 0.0) -> np.ndarray:
    """Compute zero-roll ROS camera orientation (+Z forward, +Y down, +X right ~= world +Y)."""
    fwd = np.asarray(target, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    approx_right = np.array([math.sin(roll_rad), math.cos(roll_rad), 0.0], dtype=np.float64)
    down = np.cross(fwd, approx_right)
    down /= np.linalg.norm(down)
    right = np.cross(down, fwd)
    right /= np.linalg.norm(right)
    return _R_to_xyzw(np.column_stack([right, down, fwd]))


def _wrist_cam_xyzw(tilt_deg: float) -> tuple[float, float, float, float]:
    """ROS camera orientation on wrist_3_link: +X_cam=-Y_flange, +Y_cam=+X_flange, tilted inward toward tool tips."""
    R0 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    t = math.radians(tilt_deg)
    Rx_t = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(t), -math.sin(t)], [0.0, math.sin(t), math.cos(t)]],
        dtype=np.float64,
    )
    q = _R_to_xyzw(R0 @ Rx_t)
    return tuple(float(v) for v in q)


def _tool_down_R(yaw: float) -> np.ndarray:
    """Top-down gripper rotation matrix: tool +Z points straight down, +X (cam bracket) at `yaw`."""
    tx = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    tz = np.array([0.0, 0.0, -1.0])
    ty = np.cross(tz, tx)
    return np.column_stack([tx, ty, tz])


def _solve_ik(
    q_init: np.ndarray,
    offset: np.ndarray,
    target_pos: np.ndarray,
    target_R: np.ndarray,
    max_iters: int = 100,
) -> tuple[np.ndarray, float, float]:
    """Damped least-squares IK warm-started from `q_init` within UR3 gateway limits."""
    q = np.clip(np.asarray(q_init, dtype=np.float64), J_MIN_RAD, J_MAX_RAD)
    for _ in range(max_iters):
        T = uk.tcp(q, offset)
        dp = target_pos - T[:3, 3]
        drot = uk.rotvec(target_R @ T[:3, :3].T)
        if np.linalg.norm(dp) < 5e-4 and np.linalg.norm(drot) < 5e-3:
            break
        err = np.concatenate([dp, drot])
        dq, _ = uk.dls_step(q, offset, 0.6 * err, damping=0.04)
        dq = np.clip(dq, -0.25, 0.25)
        q = np.clip(q + dq, J_MIN_RAD, J_MAX_RAD)
    T_final = uk.tcp(q, offset)
    pos_err = float(np.linalg.norm(target_pos - T_final[:3, 3]))
    _, sigma_fin = uk.dls_step(q, offset, np.zeros(6), damping=0.04)
    return q, pos_err, sigma_fin


def _interp_segment(q0: np.ndarray, q1: np.ndarray, g0: float, g1: float, steps: int) -> list[tuple[np.ndarray, float]]:
    """Cosine-eased trajectory segment from (q0, g0) to (q1, g1)."""
    out = []
    for k in range(1, steps + 1):
        s = 0.5 * (1.0 - math.cos(math.pi * k / steps))
        out.append(((1.0 - s) * q0 + s * q1, (1.0 - s) * g0 + s * g1))
    return out


def _build_block_cfgs(layout: dict, assets_dir: Path) -> tuple[dict[str, RigidObjectCfg], list[dict]]:
    """Build 20 RigidObjectCfg entries backed by converted CAD USD assets."""
    manifest_path = assets_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"CAD block manifest not found at {manifest_path}. Run scripts/convert_cad_blocks.py first."
        )
    manifest = json.loads(manifest_path.read_text())
    roster = layout["blocks"]["roster"]

    rigid_objects: dict[str, RigidObjectCfg] = {}
    block_meta: list[dict] = []
    idx = 0
    for variant_id, count in roster.items():
        if variant_id not in manifest:
            raise KeyError(f"Variant {variant_id!r} missing from {manifest_path}")
        entry = manifest[variant_id]
        usd_path = assets_dir / entry["usd"]
        if not usd_path.is_file():
            raise FileNotFoundError(f"Missing block USD: {usd_path}")

        for _ in range(int(count)):
            name = f"block_{idx:02d}"
            # Keep collision_props=None and mass_props=None so the USD's invisible convexHull collider
            # and MassAPI remain untouched (no collision attached to high-poly visual meshes).
            rigid_objects[name] = RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{name}",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=str(usd_path),
                    rigid_props=PhysxRigidBodyCfg(
                        max_depenetration_velocity=0.5,
                        disable_gravity=False,
                    ),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.36, -0.24, 0.04 + idx * 0.005)),
            )
            block_meta.append(
                {
                    "name": name,
                    "variant": variant_id,
                    "color": entry["color"],
                    "model": entry["model"],
                    "defect": entry["defect"],
                    "size_m": entry["size_m"],
                }
            )
            idx += 1
    return rigid_objects, block_meta


def _spawn_static_cuboid(
    prim_path: str,
    size: tuple[float, float, float],
    pos: tuple[float, float, float],
    color: tuple[float, float, float],
    roughness: float = 0.65,
    metallic: float = 0.0,
    collide: bool = True,
    rot: tuple[float, float, float, float] | None = None,
) -> None:
    cfg = sim_utils.CuboidCfg(
        size=size,
        collision_props=sim_utils.UsdPhysicsCollisionCfg() if collide else None,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=roughness, metallic=metallic),
    )
    cfg.func(prim_path, cfg, translation=pos, orientation=rot)


def _spawn_static_cylinder(
    prim_path: str,
    radius: float,
    height: float,
    pos: tuple[float, float, float],
    color: tuple[float, float, float],
    roughness: float = 0.4,
    metallic: float = 0.5,
    collide: bool = False,
    rot: tuple[float, float, float, float] | None = None,
) -> None:
    cfg = sim_utils.CylinderCfg(
        radius=radius,
        height=height,
        collision_props=sim_utils.UsdPhysicsCollisionCfg() if collide else None,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=roughness, metallic=metallic),
    )
    cfg.func(prim_path, cfg, translation=pos, orientation=rot)


def _spawn_bin(prim_prefix: str, spec: dict, with_euro_rim: bool = False) -> None:
    """Spawn an open-top static bin (floor + 4 walls + optional flanged Euro rim)."""
    cx, cy, z0 = (float(v) for v in spec["center"])
    ix, iy, iz = (float(v) for v in spec["inner_size"])
    wt = float(spec["wall_thickness"])
    ft = float(spec["floor_thickness"])
    color = tuple(float(c) for c in spec["color"])

    parts = [
        ("floor", (ix + 2 * wt, iy + 2 * wt, ft), (cx, cy, z0 + 0.5 * ft), color, True),
        ("wall_px", (wt, iy + 2 * wt, iz), (cx + 0.5 * (ix + wt), cy, z0 + 0.5 * iz), color, True),
        ("wall_nx", (wt, iy + 2 * wt, iz), (cx - 0.5 * (ix + wt), cy, z0 + 0.5 * iz), color, True),
        ("wall_py", (ix, wt, iz), (cx, cy + 0.5 * (iy + wt), z0 + 0.5 * iz), color, True),
        ("wall_ny", (ix, wt, iz), (cx, cy - 0.5 * (iy + wt), z0 + 0.5 * iz), color, True),
    ]
    for suffix, size, pos, col, collide in parts:
        _spawn_static_cuboid(f"{prim_prefix}/{suffix}", size, pos, col, roughness=0.45, collide=collide)

    if with_euro_rim:
        rw = float(spec.get("rim_width", 0.016))
        rh = float(spec.get("rim_height", 0.014))
        rim_col = tuple(min(1.0, c + 0.04) for c in color)
        ox = ix + 2 * rw
        oy = iy + 2 * rw
        rz = z0 + iz - 0.5 * rh
        rim_parts = [
            ("rim_px", (rw, oy, rh), (cx + 0.5 * (ix + rw), cy, rz)),
            ("rim_nx", (rw, oy, rh), (cx - 0.5 * (ix + rw), cy, rz)),
            ("rim_py", (ix, rw, rh), (cx, cy + 0.5 * (iy + rw), rz)),
            ("rim_ny", (ix, rw, rh), (cx, cy - 0.5 * (iy + rw), rz)),
        ]
        for suffix, size, pos in rim_parts:
            _spawn_static_cuboid(f"{prim_prefix}/{suffix}", size, pos, rim_col, roughness=0.44, collide=True)

        # Dark recessed stacking pockets flush along the top lip (matching Euro box)
        slot_z = z0 + iz + 0.0004
        slot_col = (0.045, 0.048, 0.055)
        _spawn_static_cuboid(f"{prim_prefix}/slot_py", (0.007, 0.018, 0.001), (cx, cy + 0.5 * (iy + rw), slot_z), slot_col, collide=False)
        _spawn_static_cuboid(f"{prim_prefix}/slot_ny", (0.007, 0.018, 0.001), (cx, cy - 0.5 * (iy + rw), slot_z), slot_col, collide=False)
        for i, sy in enumerate((cy - 0.09, cy + 0.09)):
            _spawn_static_cuboid(f"{prim_prefix}/slot_pxwall_{i}", (0.018, 0.007, 0.001), (cx + 0.5 * (ix + rw), sy, slot_z), slot_col, collide=False)
            _spawn_static_cuboid(f"{prim_prefix}/slot_nxwall_{i}", (0.018, 0.007, 0.001), (cx - 0.5 * (ix + rw), sy, slot_z), slot_col, collide=False)


def _spawn_cell_environment(layout: dict) -> None:
    """Spawn white acrylic worktop, mounting bolts, lower pedestal, tan workshop floor, Jetson, and camera mast."""
    tbl = layout["table"]
    tx, ty, tz = (float(v) for v in tbl["center"])
    sx, sy, sz = (float(v) for v in tbl["size"])
    tcol = tuple(float(c) for c in tbl["color"])

    # Primary white acrylic worktop with top surface at tz (0.0 m)
    _spawn_static_cuboid("/World/Table", (sx, sy, sz), (tx, ty, tz - 0.5 * sz), tcol, roughness=0.55, collide=True)
    # 4 hex screw heads along the front/edge of the acrylic sheet
    for i, (bx, by) in enumerate(((0.565, -0.625), (0.565, -0.260), (0.565, 0.115), (0.20, -0.630))):
        _spawn_static_cylinder(f"/World/TableBolt_{i}", 0.004, 0.002, (bx, by, tz + 0.0008), (0.45, 0.46, 0.48), metallic=0.8)

    # Lower white table/pedestal extending forward under the camera mast
    _spawn_static_cuboid("/World/FrontPedestal", (0.42, 0.74, 0.04), (0.80, -0.25, -0.045), (0.82, 0.83, 0.85), roughness=0.55, collide=False)
    # Warm tan workshop floor visible on the margins
    _spawn_static_cuboid("/World/WorkshopFloor", (4.0, 4.0, 0.04), (0.0, 0.0, -0.82), (0.52, 0.44, 0.34), roughness=0.85, collide=False)

    props = layout.get("props", {})
    if "jetson" in props:
        j_cfg = props["jetson"]
        jx, jy, jz = (float(v) for v in j_cfg["center"])
        j_rot = _yaw_to_xyzw(math.radians(float(j_cfg.get("yaw_deg", 0.0))))
        _spawn_static_cuboid("/World/Props/JetsonBody", (0.105, 0.105, 0.032), (jx, jy, jz + 0.016), (0.035, 0.038, 0.042), roughness=0.45, metallic=0.20, collide=False, rot=j_rot)
        _spawn_static_cylinder("/World/Props/JetsonFan", 0.024, 0.004, (jx, jy, jz + 0.033), (0.02, 0.02, 0.025), roughness=0.5, metallic=0.1, collide=False)
        _spawn_static_cuboid("/World/Props/JetsonPorts", (0.025, 0.070, 0.024), (jx - 0.038, jy + 0.015, jz + 0.018), (0.55, 0.56, 0.60), roughness=0.3, metallic=0.85, collide=False, rot=j_rot)
        _spawn_static_cuboid("/World/Props/JetsonLED", (0.008, 0.008, 0.006), (jx - 0.040, jy - 0.030, jz + 0.034), (0.08, 0.85, 0.15), roughness=0.2, collide=False, rot=j_rot)

    if "camera_mast" in props:
        m_cfg = props["camera_mast"]
        mx, my, mz = (float(v) for v in m_cfg["pos"])
        msx, msy, msz = (float(v) for v in m_cfg["size"])
        actual_h = min(msz, 0.66)
        _spawn_static_cuboid("/World/Props/CameraMast", (msx, msy, actual_h), (mx, my, mz + 0.5 * actual_h), (0.34, 0.36, 0.38), roughness=0.35, metallic=0.7, collide=False)
        _spawn_static_cuboid("/World/Props/CameraMastGroove", (msx + 0.002, 0.008, actual_h), (mx, my, mz + 0.5 * actual_h), (0.12, 0.13, 0.14), roughness=0.5, collide=False)


def _author_tapered_finger_mesh(stage, prim_path: str, is_left: bool) -> None:
    """Create a realistic curved tapered matte-black parallel gripper finger mesh.

    In its local frame, the flat inner gripping surface sits at `y = 0`, `z` spans from
    `z = 0.086 m` (rail mount) down to `z = 0.1773 m` (TCP tip), and `x` spans `[-0.011, +0.011]`.
    `is_left=True` puts the outer curved back on `+Y`; `is_left=False` mirrors onto `-Y`.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    # 2D profile (y_inner_to_outer >= 0, z_from_flange)
    profile_yz = [
        (0.000, 0.1773),
        (0.006, 0.1773),
        (0.011, 0.1580),
        (0.022, 0.1320),
        (0.034, 0.1080),
        (0.036, 0.0860),
        (0.002, 0.0860),
        (0.001, 0.1450),
    ]
    n = len(profile_yz)
    sgn = 1.0 if is_left else -1.0
    hx = 0.011

    verts = []
    for x in (-hx, +hx):
        for y_mag, z in profile_yz:
            verts.append((x, sgn * y_mag, z))

    faces = []
    # Side polygons (ear-fan from vertex 0)
    for i in range(1, n - 1):
        faces.append((0, i, i + 1) if is_left else (0, i + 1, i))
        faces.append((n, n + i + 1, n + i) if is_left else (n, n + i, n + i + 1))
    # Extruded quads connecting front (-hx) and back (+hx) rings
    for i in range(n):
        j = (i + 1) % n
        if is_left:
            faces.append((i, j + n, j))
            faces.append((i, i + n, j + n))
        else:
            faces.append((i, j, j + n))
            faces.append((i, j + n, i + n))

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*v) for v in verts]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([idx for tri in faces for idx in tri]))

    mat_path = f"{prim_path}/FingerMat"
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.012, 0.013, 0.016))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.08)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


def _spawn_visual_gripper(stage, wrist_prim_path: str, wr_cfg: dict) -> tuple:
    """Attach detailed Damiao gripper + wrist camera bracket under `wrist_3_link`."""
    from pxr import Gf, UsdGeom

    grp_root = f"{wrist_prim_path}/gripper"
    UsdGeom.Xform.Define(stage, grp_root)

    # Flange adapter + center matte-black body (tool flange is at z=0, tool +Z points toward TCP)
    _spawn_static_cylinder(f"{grp_root}/collar", 0.032, 0.018, (0.0, 0.0, 0.009), (0.35, 0.36, 0.39), metallic=0.80, roughness=0.30)
    _spawn_static_cuboid(f"{grp_root}/palm", (0.042, 0.064, 0.064), (0.0, 0.0, 0.052), (0.016, 0.018, 0.022), roughness=0.48, metallic=0.10, collide=False)

    # Brushed-silver Damiao motor drum on +Y_flange (left in cam_wrist) and aluminum guide block on -Y_flange (right in cam_wrist)
    _spawn_static_cylinder(f"{grp_root}/motor_drum", 0.026, 0.048, (0.0, 0.032, 0.054), (0.52, 0.54, 0.58), metallic=0.88, roughness=0.26)
    _spawn_static_cuboid(f"{grp_root}/alu_block", (0.046, 0.030, 0.048), (0.0, -0.028, 0.060), (0.58, 0.60, 0.64), metallic=0.86, roughness=0.25, collide=False)

    # Sleek matte-black L-shaped wrist camera bracket along +X_flange; camera housing sits STRICTLY BEHIND cam_wrist!
    cam_pos = tuple(float(v) for v in wr_cfg["pos"])
    _spawn_static_cuboid(f"{grp_root}/cam_arm", (0.072, 0.026, 0.012), (0.054, 0.0, -0.002), (0.018, 0.019, 0.022), roughness=0.50, metallic=0.05, collide=False)
    _spawn_static_cuboid(f"{grp_root}/cam_head", (0.026, 0.038, 0.018), (cam_pos[0], 0.0, cam_pos[2] - 0.016), (0.015, 0.016, 0.019), roughness=0.45, metallic=0.10, collide=False)

    # Articulated tapered fingers translating along +-Y_flange
    left_xf = UsdGeom.Xform.Define(stage, f"{grp_root}/finger_left")
    left_op = left_xf.AddTranslateOp()
    _author_tapered_finger_mesh(stage, f"{grp_root}/finger_left/mesh", is_left=True)

    right_xf = UsdGeom.Xform.Define(stage, f"{grp_root}/finger_right")
    right_op = right_xf.AddTranslateOp()
    _author_tapered_finger_mesh(stage, f"{grp_root}/finger_right/mesh", is_left=False)

    left_op.Set(Gf.Vec3d(0.0, 0.0473, 0.0))
    right_op.Set(Gf.Vec3d(0.0, -0.0473, 0.0))
    return left_op, right_op


def _set_gripper_visual(left_op, right_op, grip_norm: float) -> None:
    """Update visual finger opening from normalized command `grip_norm` in [0 open .. 1 closed]."""
    from pxr import Gf

    half_gap = 0.0473 * (1.0 - float(np.clip(grip_norm, 0.0, 1.0))) + 0.0004
    left_op.Set(Gf.Vec3d(0.0, half_gap, 0.0))
    right_op.Set(Gf.Vec3d(0.0, -half_gap, 0.0))


def _randomize_lighting(stage, rng: np.random.Generator, fixed: bool = False) -> None:
    from pxr import Gf, UsdLux

    dome = stage.GetPrimAtPath("/World/DomeLight")
    if dome.IsValid():
        light = UsdLux.DomeLight(dome)
        light.GetIntensityAttr().Set(880.0 if fixed else float(rng.uniform(760.0, 1020.0)))
        tint = np.array([1.0, 1.0, 1.0]) if fixed else rng.uniform(0.95, 1.03, size=3)
        light.GetColorAttr().Set(Gf.Vec3f(float(tint[0]), float(tint[1]), float(tint[2])))
    dist = stage.GetPrimAtPath("/World/DistantLight")
    if dist.IsValid():
        light = UsdLux.DistantLight(dist)
        light.GetIntensityAttr().Set(820.0 if fixed else float(rng.uniform(680.0, 980.0)))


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


def _sample_block_poses(layout: dict, block_meta: list[dict], rng: np.random.Generator) -> np.ndarray:
    """Scatter 20 CAD blocks inside the source crate floor with 50/50 open/closed face up."""
    crate = layout["source_crate"]
    cx, cy, z0 = (float(v) for v in crate["center"])
    ix, iy, _ = (float(v) for v in crate["inner_size"])
    ft = float(crate["floor_thickness"])

    margin_x = 0.036
    margin_y = 0.038
    poses = np.zeros((len(block_meta), 7), dtype=np.float32)
    placed_xy: list[tuple[float, float]] = []

    for i, meta in enumerate(block_meta):
        thick = float(meta["size_m"][2])
        layer = 0
        chosen = None
        for _ in range(45):
            x = float(rng.uniform(cx - 0.5 * ix + margin_x, cx + 0.5 * ix - margin_x))
            y = float(rng.uniform(cy - 0.5 * iy + margin_y, cy + 0.5 * iy - margin_y))
            if all(math.hypot(x - px, y - py) > 0.056 for px, py in placed_xy):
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
        flipped = bool(rng.integers(0, 2))
        z = z0 + ft + 0.5 * thick + 0.005 + layer * (thick + 0.008)
        poses[i, :3] = [chosen[0], chosen[1], z]
        poses[i, 3:] = _yaw_to_xyzw(yaw, flipped=flipped)
    return poses


def _pose_check_block_poses(layout: dict, block_meta: list[dict]) -> np.ndarray:
    """Deterministic scatter approximating the 6 blocks visible in live cam2_live.jpg (rest parked out of crate)."""
    # Park unused blocks off-table at z=-0.40, and place visible sample blocks at clean spots in crate
    poses = np.zeros((len(block_meta), 7), dtype=np.float32)
    sample_spots = {
        # (target_color, x, y, yaw_deg, flipped)
        0: (0.355, -0.325, -20.0, True),   # blue closed-up left
        1: (0.375, -0.265, 8.0, True),     # blue near center
        2: (0.415, -0.205, -135.0, True),  # blue right-center
        10: (0.435, -0.310, 75.0, False),  # black open-up (busbar visible)
        18: (0.355, -0.175, -48.0, False), # beige WTN4 open-up
        19: (0.445, -0.175, 110.0, True),  # beige WTN4 closed-up
    }
    cx, cy, z0 = (float(v) for v in layout["source_crate"]["center"])
    ft = float(layout["source_crate"]["floor_thickness"])
    for i, meta in enumerate(block_meta):
        thick = float(meta["size_m"][2])
        if i in sample_spots:
            x, y, yaw_deg, flipped = sample_spots[i]
            poses[i, :3] = [x, y, z0 + ft + 0.5 * thick + 0.002]
            poses[i, 3:] = _yaw_to_xyzw(math.radians(yaw_deg), flipped=flipped)
        else:
            # Hide extra blocks neatly off-scene so pose-check matches the 6-block live table
            poses[i, :3] = [cx + 2.5 + 0.1 * i, cy, -0.40]
            poses[i, 3:] = _yaw_to_xyzw(0.0)
    return poses


def _plan_pick_and_lift(
    q_start: np.ndarray,
    offset: np.ndarray,
    block_pose7: np.ndarray,
    block_meta: dict,
    layout: dict,
    rng: np.random.Generator,
) -> tuple[list[tuple[np.ndarray, float]], float] | None:
    """Plan a joint-space pick-and-lift trajectory for `block_pose7`. Returns (steps, max_err) or None."""
    bx, by, bz = (float(v) for v in block_pose7[:3])
    max_reach_r = float(layout["blocks"].get("max_reach_r", 0.48))
    r = math.hypot(bx, by)
    if r > max_reach_r or bz < 0.005:
        return None

    R_blk = uk.quat_to_R(*block_pose7[3:7])
    # Block local X axis is the 60mm long edge; gripper +Y_flange (fingers) opens perpendicular to +X_flange.
    # Aligning +X_flange along the block's long edge makes fingers pinch across the 46.5mm width!
    long_yaw = math.atan2(R_blk[1, 0], R_blk[0, 0])
    yaw_home = math.atan2(-0.948, -0.314)
    cand_a = long_yaw
    cand_b = long_yaw + math.pi
    def _wrap_diff(a: float, b: float) -> float:
        return abs((a - b + math.pi) % (2 * math.pi) - math.pi)
    base_yaw = cand_a if _wrap_diff(cand_a, yaw_home) <= _wrap_diff(cand_b, yaw_home) else cand_b
    grasp_yaw = base_yaw + float(rng.uniform(-0.05, 0.05))
    R_grasp = _tool_down_R(grasp_yaw)

    pre_z = 0.118 if r < 0.44 else 0.095
    grasp_z = max(bz + 0.002, 0.013)
    pre_pos = np.array([bx, by, pre_z])
    grasp_pos = np.array([bx, by, grasp_z])
    lift_pos = np.array([bx, by, pre_z + 0.015])
    home_lift_pos = np.array(layout["blocks"].get("lift_target", [0.26, -0.22, 0.21]), dtype=np.float64)

    q_pre, err1, sig1 = _solve_ik(q_start, offset, pre_pos, R_grasp)
    q_grasp, err2, sig2 = _solve_ik(q_pre, offset, grasp_pos, R_grasp)
    q_lift, err3, sig3 = _solve_ik(q_grasp, offset, lift_pos, R_grasp)
    q_end, err4, sig4 = _solve_ik(q_lift, offset, home_lift_pos, R_grasp)

    max_err = max(err1, err2, err3, err4)
    min_sig = min(sig1, sig2, sig3, sig4)
    if max_err > 0.006 or min_sig < 0.015:
        return None

    # Normalized close width calibrated to Damiao open=94.6mm closed=0.7mm
    block_w = float(block_meta["size_m"][1])
    g_grasp = float(np.clip((0.0946 - (block_w - 0.004)) / (0.0946 - 0.0007), 0.45, 0.85))

    traj: list[tuple[np.ndarray, float]] = []
    for _ in range(3):
        traj.append((q_start.copy(), 0.0))
    traj.extend(_interp_segment(q_start, q_pre, 0.0, 0.0, 18))
    traj.extend(_interp_segment(q_pre, q_grasp, 0.0, 0.0, 14))
    traj.extend(_interp_segment(q_grasp, q_grasp, 0.0, g_grasp, 10))
    traj.extend(_interp_segment(q_grasp, q_lift, g_grasp, g_grasp, 16))
    traj.extend(_interp_segment(q_lift, q_end, g_grasp, g_grasp, 12))
    return traj, max_err


def main() -> int:
    layout = json.loads(Path(args_cli.layout).read_text())
    rng = np.random.default_rng(args_cli.seed)

    assets_dir = Path(args_cli.assets_dir or layout["blocks"]["assets_dir"])
    q_home = np.radians(layout["home_joints_deg"]).astype(np.float64)
    tool_offset_m = float(layout["tool_offset_m"])
    offset = np.eye(4, dtype=np.float64)
    offset[2, 3] = tool_offset_m

    block_cfgs, block_meta = _build_block_cfgs(layout, assets_dir)

    ov_cfg = layout["cam_overhead"]
    if args_cli.cam2_full_sensor:
        ov_w = int(ov_cfg.get("full_sensor_width", 640))
        ov_h = int(ov_cfg.get("full_sensor_height", 640))
        ov_fl = float(ov_cfg.get("full_sensor_focal_length", 21.16))
    else:
        ov_w = int(ov_cfg["width"])
        ov_h = int(ov_cfg["height"])
        ov_fl = float(ov_cfg["focal_length"])
    ov_ap = float(ov_cfg.get("horizontal_aperture", 20.955))

    wr_cfg = layout["cam_wrist"]
    wr_w = int(wr_cfg["width"])
    wr_h = int(wr_cfg["height"])
    wr_fl = float(wr_cfg["focal_length"])
    wr_ap = float(wr_cfg.get("horizontal_aperture", 20.955))
    wr_rot = _wrist_cam_xyzw(float(wr_cfg.get("tilt_deg", 12.5)))

    @configclass
    class KittingSceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(
            prim_path="/World/defaultGroundPlane",
            spawn=sim_utils.GroundPlaneCfg(),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.84)),
        )
        dome_light = AssetBaseCfg(
            prim_path="/World/DomeLight",
            spawn=sim_utils.DomeLightCfg(intensity=1320.0, color=(1.0, 1.0, 1.0)),
        )
        distant_light = AssetBaseCfg(
            prim_path="/World/DistantLight",
            spawn=sim_utils.DistantLightCfg(intensity=1150.0, color=(1.0, 0.99, 0.97), angle=2.5),
            init_state=AssetBaseCfg.InitialStateCfg(rot=(0.18, -0.10, 0.0, 0.978)),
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
            height=ov_h,
            width=ov_w,
            data_types=["rgb"],
            renderer_cfg=IsaacRtxRendererCfg(),
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=ov_fl,
                focus_distance=0.85,
                horizontal_aperture=ov_ap,
                clipping_range=(0.05, 20.0),
            ),
        )
        cam_wrist: CameraCfg = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/wrist_3_link/cam_wrist",
            update_period=0.0,
            height=wr_h,
            width=wr_w,
            data_types=["rgb"],
            renderer_cfg=IsaacRtxRendererCfg(),
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=wr_fl,
                focus_distance=0.30,
                horizontal_aperture=wr_ap,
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
        sim.set_camera_view([0.65, -0.75, 0.72], [0.24, -0.24, 0.08])

        scene = instantiate(KittingSceneCfg(num_envs=1, env_spacing=3.0))

        _spawn_cell_environment(layout)
        _spawn_bin("/World/Bins/SourceCrate", layout["source_crate"], with_euro_rim=True)
        _spawn_bin("/World/Bins/KitBin", layout["kit_bin"], with_euro_rim=False)
        _spawn_bin("/World/Bins/RejectBin", layout["reject_bin"], with_euro_rim=False)

        left_op, right_op = _spawn_visual_gripper(
            sim.stage, "/World/envs/env_0/Robot/wrist_3_link", wr_cfg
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
        ov_q_xyzw = _overhead_cam_xyzw(ov_base_pos, ov_base_tgt, roll_rad=0.0)

        if args_cli.pose_check:
            _randomize_lighting(sim.stage, rng, fixed=True)
            cam_overhead.set_world_poses(
                positions=torch.tensor((ov_base_pos + env_origin)[None, :], dtype=torch.float32, device=sim.device),
                orientations=torch.tensor(ov_q_xyzw[None, :], dtype=torch.float32, device=sim.device),
                convention="ros",
            )
            q_live = np.radians(layout["live_check_joints_deg"]).astype(np.float64)
            q_live_t = torch.tensor(q_live, dtype=torch.float32, device=sim.device).unsqueeze(0)
            robot.write_joint_position_to_sim_index(position=q_live_t)
            robot.write_joint_velocity_to_sim_index(velocity=zero_vel_robot)
            robot.actuators.target_command.set_position_index(value=q_live_t)

            chk_poses = _pose_check_block_poses(layout, block_meta)
            chk_poses[:, :3] += env_origin[None, :]
            blocks.write_body_pose_to_sim_index(
                body_poses=torch.tensor(chk_poses, dtype=torch.float32, device=sim.device).unsqueeze(0)
            )
            blocks.write_body_velocity_to_sim_index(body_velocities=zero_vel_blocks)
            _set_gripper_visual(left_op, right_op, 1.0)
            scene.write_data_to_sim()

            for s_i in range(24):
                robot.actuators.target_command.set_position_index(value=q_live_t)
                scene.write_data_to_sim()
                sim.step(render=(s_i == 23))
                scene.update(sim_dt)

            rgb_ov = _extract_rgb(cam_overhead)
            rgb_wr = _extract_rgb(cam_wrist)
            cv2.imwrite(str(out_root / "cam_overhead.jpg"), cv2.cvtColor(rgb_ov, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(out_root / "cam_wrist.jpg"), cv2.cvtColor(rgb_wr, cv2.COLOR_RGB2BGR))
            print(f"[OK] pose-check saved to {out_root} (ov={rgb_ov.shape}, wr={rgb_wr.shape})")
            return 0

        generated = 0
        attempts = 0
        max_attempts = args_cli.num_episodes * 4

        while generated < args_cli.num_episodes and attempts < max_attempts:
            attempts += 1
            target_color = args_cli.colors[generated % len(args_cli.colors)]

            # Randomize lighting & slight overhead camera jitter per episode
            _randomize_lighting(sim.stage, rng, fixed=False)
            jitter_eye = ov_base_pos + env_origin + rng.uniform(-0.006, 0.006, size=3)
            jitter_tgt = ov_base_tgt + env_origin + rng.uniform(-0.005, 0.005, size=3)
            jitter_roll = float(rng.uniform(-0.015, 0.015))
            jitter_q = _overhead_cam_xyzw(jitter_eye, jitter_tgt, roll_rad=jitter_roll)
            cam_overhead.set_world_poses(
                positions=torch.tensor(jitter_eye[None, :], dtype=torch.float32, device=sim.device),
                orientations=torch.tensor(jitter_q[None, :], dtype=torch.float32, device=sim.device),
                convention="ros",
            )

            # Reset robot to jittered home pose and open gripper
            q_init = np.clip(q_home + rng.uniform(-0.05, 0.05, size=6), J_MIN_RAD, J_MAX_RAD)
            q_init_t = torch.tensor(q_init, dtype=torch.float32, device=sim.device).unsqueeze(0)
            robot.write_joint_position_to_sim_index(position=q_init_t)
            robot.write_joint_velocity_to_sim_index(velocity=zero_vel_robot)
            robot.actuators.target_command.set_position_index(value=q_init_t)

            # Drop 20 CAD blocks into the source crate and settle physics
            init_poses = _sample_block_poses(layout, block_meta, rng)
            init_poses[:, :3] += env_origin[None, :]
            blocks.write_body_pose_to_sim_index(
                body_poses=torch.tensor(init_poses, dtype=torch.float32, device=sim.device).unsqueeze(0)
            )
            blocks.write_body_velocity_to_sim_index(body_velocities=zero_vel_blocks)
            _set_gripper_visual(left_op, right_op, 0.0)
            scene.write_data_to_sim()

            for step_i in range(36):
                robot.actuators.target_command.set_position_index(value=q_init_t)
                scene.write_data_to_sim()
                sim.step(render=(step_i == 35))
                scene.update(sim_dt)

            # Pick a reachable settled block of the target color (prefer top-most / unobstructed)
            settled = blocks.data.body_link_pose_w.torch[0].cpu().numpy().copy()
            settled[:, :3] -= env_origin[None, :]
            candidates = [i for i, m in enumerate(block_meta) if m["color"] == target_color]
            candidates.sort(key=lambda idx: float(settled[idx, 2]), reverse=True)
            top_k = candidates[: min(4, len(candidates))]
            rng.shuffle(top_k)
            candidates = top_k + candidates[len(top_k) :]

            plan_result = None
            target_idx = -1
            for cand in candidates:
                res = _plan_pick_and_lift(q_init, offset, settled[cand], block_meta[cand], layout, rng)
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
            grip_engage = max(0.35, max(g for _, g in traj) * 0.85)

            for frame_idx, (q_cmd, g_cmd) in enumerate(traj):
                q_cmd_t = torch.tensor(q_cmd, dtype=torch.float32, device=sim.device).unsqueeze(0)
                for sub in range(substeps):
                    robot.actuators.target_command.set_position_index(value=q_cmd_t)
                    if g_cmd >= grip_engage:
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
                        _set_gripper_visual(left_op, right_op, g_cmd)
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
                        "target_block": block_meta[target_idx]["name"],
                        "target_variant": block_meta[target_idx]["variant"],
                        "target_defect": block_meta[target_idx]["defect"],
                        "ik_max_err_m": round(ik_err, 5),
                    },
                    indent=2,
                )
                + "\n"
            )
            print(
                f"[OK] ep_{generated:04d}: {len(traj)} frames @ {fps} Hz | {task_str!r} "
                f"(variant={block_meta[target_idx]['variant']}, ik_err={ik_err * 1000:.2f} mm)"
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
