#!/usr/bin/env python3
"""Generate simulated UR3 switchgear kitting episodes in Isaac Sim 6.2 / Isaac Lab 3.0.

Spawns the UR3 arm (aligned 1:1 with `scripts/ur_kinematics.py`), multi-part OpenArm parallel-link
gripper (CAD from enactic/openarm_description) with wrist camera mount, calibrated table/bins/Jetson/mast cell setup, and 20 rigid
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
import re
import shutil
import sys
import time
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
    parser.add_argument(
        "--clean-fraction",
        type=float,
        default=0.20,
        help="Fraction of episodes using nominal calibrated lighting/materials/clutter/optics (block poses & arm start stay randomized).",
    )
    parser.add_argument("--cam2-full-sensor", action="store_true", help="Render cam2 at 640x640 full-sensor FOV.")
    parser.add_argument("--pose-check", action="store_true", help="Render live-cell reference pose and exit.")
    parser.add_argument("--save-debug-frames", action="store_true", help="Print frame stats per episode.")
    parser.add_argument(
        "--keep-rejected",
        action="store_true",
        help="Keep episodes that fail the quality check under <out>/rejected/ instead of deleting them.",
    )
    parser.add_argument(
        "--episodes-per-scene",
        type=int,
        default=3,
        help="Reuse one settled pile for this many episodes (one per colour in turn) before dropping a new pile.",
    )
    parser.add_argument(
        "--max-attempts-factor",
        type=float,
        default=6.0,
        help="Give up after num-episodes x this many scene attempts (scenes without a graspable block or failed QC).",
    )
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
import sim_scene_logic as sl  # noqa: E402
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


def _wrist_cam_xyzw(tilt_deg: float, roll_deg: float = 0.0) -> tuple[float, float, float, float]:
    """ROS camera orientation on wrist_3_link: +X_cam=-Y_flange, +Y_cam=+X_flange, tilted inward toward tool tips."""
    R0 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    t = math.radians(tilt_deg)
    r = math.radians(roll_deg)
    Rx_t = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(t), -math.sin(t)], [0.0, math.sin(t), math.cos(t)]],
        dtype=np.float64,
    )
    Rz_r = np.array(
        [[math.cos(r), -math.sin(r), 0.0], [math.sin(r), math.cos(r), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    q = _R_to_xyzw(R0 @ Rx_t @ Rz_r)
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
                        # Damping stands in for the friction/air drag that stops real thin plates spinning forever
                        # on an edge contact: without it a pile never comes to rest in simulation.
                        linear_damping=1.0,
                        angular_damping=5.0,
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


def _build_brown_conrady_map(
    out_w: int,
    out_h: int,
    render_w: int,
    render_h: int,
    render_fl: float,
    render_ap: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    k1: float,
    k2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact OpenCV Brown-Conrady distortion remap from wide pinhole (render_w x render_h) -> (out_w x out_h)."""
    uu, vv = np.meshgrid(np.arange(out_w, dtype=np.float64), np.arange(out_h, dtype=np.float64))
    xd = (uu - cx) / fx
    yd = (vv - cy) / fy
    rd = np.hypot(xd, yd)
    r = rd.copy()
    for _ in range(20):
        r2 = r * r
        f_val = r * (1.0 + k1 * r2 + k2 * r2 * r2) - rd
        df_val = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r2 * r2
        r = np.clip(r - f_val / np.maximum(df_val, 0.1), 0.0, 2.5)
    ratio = np.where(rd > 1e-12, r / np.maximum(rd, 1e-12), 1.0)
    f_ren = (render_fl / render_ap) * float(render_w)
    map_x = (f_ren * (xd * ratio) + 0.5 * float(render_w)).astype(np.float32)
    map_y = (f_ren * (yd * ratio) + 0.5 * float(render_h)).astype(np.float32)
    return map_x, map_y


def _apply_wrist_distortion(rgb: np.ndarray, wrist_map: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    """Apply precomputed Brown-Conrady wrist lens distortion remap to uint8 RGB image."""
    if wrist_map is None:
        return rgb
    return cv2.remap(rgb, wrist_map[0], wrist_map[1], interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _ensure_scene_textures(tex_dir: Path) -> dict[str, Path]:
    """Generate and cache procedural tabletop/crate scuff & printed card textures outside git."""
    tex_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "table_albedo": tex_dir / "table_scuff_albedo_v1.png",
        "table_rough": tex_dir / "table_scuff_roughness_v1.png",
        "crate_albedo": tex_dir / "crate_grain_albedo_v1.png",
        "crate_rough": tex_dir / "crate_grain_roughness_v1.png",
        "charuco": tex_dir / "charuco_sheet_v1.png",
        "forgis": tex_dir / "forgis_card_v1.png",
    }
    if all(p.is_file() for p in paths.values()):
        return paths

    rng = np.random.default_rng(20261212)

    # 1. Scuffed white acrylic tabletop (albedo + blotchy roughness map)
    sz = 1024
    base = np.full((sz, sz, 3), [224.0, 221.0, 218.0], dtype=np.float32)  # RGB slight cool white
    low = cv2.resize(rng.normal(0.0, 7.0, (24, 24, 1)).astype(np.float32), (sz, sz), interpolation=cv2.INTER_CUBIC)
    mid = cv2.resize(rng.normal(0.0, 4.0, (96, 96, 1)).astype(np.float32), (sz, sz), interpolation=cv2.INTER_LINEAR)
    fine = rng.normal(0.0, 2.2, (sz, sz, 1)).astype(np.float32)
    scuff_layer = np.zeros((sz, sz, 3), dtype=np.float32)
    for _ in range(45):
        p1 = (int(rng.integers(0, sz)), int(rng.integers(0, sz)))
        p2 = (int(p1[0] + rng.integers(-180, 180)), int(p1[1] + rng.integers(-180, 180)))
        cv2.line(scuff_layer, p1, p2, (-12.0, -10.0, -6.0), int(rng.integers(2, 7)))
    scuff_layer = cv2.GaussianBlur(scuff_layer, (9, 9), 2.5)
    tbl_rgb = np.clip(base + low[..., None] + mid[..., None] + fine + scuff_layer, 170, 244).astype(np.uint8)
    cv2.imwrite(str(paths["table_albedo"]), cv2.cvtColor(tbl_rgb, cv2.COLOR_RGB2BGR))

    r_low = cv2.resize(rng.uniform(44, 96, (28, 28)).astype(np.float32), (sz, sz), interpolation=cv2.INTER_CUBIC)
    r_fine = rng.normal(0.0, 6.0, (sz, sz)).astype(np.float32)
    tbl_rough = np.clip(r_low + r_fine, 36, 118).astype(np.uint8)
    cv2.imwrite(str(paths["table_rough"]), tbl_rough)

    # 2. Molded slate-grey Euro crate polypropylene floor
    csz = 512
    c_base = np.full((csz, csz, 3), [118.0, 120.0, 125.0], dtype=np.float32)
    c_low = cv2.resize(rng.normal(0.0, 5.5, (16, 16)).astype(np.float32), (csz, csz), interpolation=cv2.INTER_CUBIC)
    c_streaks = cv2.resize(rng.normal(0.0, 3.0, (8, 128)).astype(np.float32), (csz, csz), interpolation=cv2.INTER_LINEAR)
    c_grain = rng.normal(0.0, 2.0, (csz, csz)).astype(np.float32)
    crate_rgb = np.clip(c_base + (c_low + c_streaks + c_grain)[..., None], 88, 148).astype(np.uint8)
    cv2.imwrite(str(paths["crate_albedo"]), cv2.cvtColor(crate_rgb, cv2.COLOR_RGB2BGR))

    cr_rough = np.clip(
        cv2.resize(rng.uniform(62, 108, (20, 20)).astype(np.float32), (csz, csz), interpolation=cv2.INTER_CUBIC)
        + rng.normal(0.0, 5.0, (csz, csz)).astype(np.float32),
        52,
        125,
    ).astype(np.uint8)
    cv2.imwrite(str(paths["crate_rough"]), cr_rough)

    # 3. Calibration ChArUco printed sheet
    ch_w, ch_h = 512, 384
    ch = np.full((ch_h, ch_w, 3), 240, dtype=np.uint8)
    rows, cols, sq = 5, 7, 46
    ox, oy = (ch_w - cols * sq) // 2, (ch_h - rows * sq) // 2
    for r in range(rows):
        for c in range(cols):
            x0, y0 = ox + c * sq, oy + r * sq
            if (r + c) % 2 == 0:
                cv2.rectangle(ch, (x0, y0), (x0 + sq, y0 + sq), (26, 28, 30), -1)
            else:
                # Subtle ArUco-style inner glyph inside alternating white squares
                pad = 10
                cv2.rectangle(ch, (x0 + pad, y0 + pad), (x0 + sq - pad, y0 + sq - pad), (32, 34, 36), -1)
                for br in range(3):
                    for bc in range(3):
                        if int(rng.integers(0, 2)) == 1:
                            bx0 = x0 + pad + 4 + bc * 6
                            by0 = y0 + pad + 4 + br * 6
                            cv2.rectangle(ch, (bx0, by0), (bx0 + 6, by0 + 6), (235, 235, 235), -1)
    cv2.imwrite(str(paths["charuco"]), cv2.cvtColor(ch, cv2.COLOR_RGB2BGR))

    # 4. Cell placard ("01" Forgis/NVIDIA style)
    fc = np.full((ch_h, ch_w, 3), 240, dtype=np.uint8)
    cv2.rectangle(fc, (48, 36), (ch_w - 48, ch_h - 36), (34, 36, 40), -1)
    tri = np.array([[48, 36], [190, 36], [48, 175]], dtype=np.int32)
    cv2.fillPoly(fc, [tri], (240, 108, 36))  # RGB orange
    cv2.putText(fc, "01", (195, 238), cv2.FONT_HERSHEY_SIMPLEX, 4.2, (238, 240, 242), 14, cv2.LINE_AA)
    cv2.putText(fc, "UR3_1", (180, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (195, 200, 208), 2, cv2.LINE_AA)
    cv2.imwrite(str(paths["forgis"]), cv2.cvtColor(fc, cv2.COLOR_RGB2BGR))

    return paths


def _spawn_textured_quad(
    stage,
    prim_path: str,
    size_xy: tuple[float, float],
    pos: tuple[float, float, float],
    yaw_rad: float,
    albedo_path: Path,
    roughness_path: Path | None = None,
    roughness_val: float = 0.35,
    metallic: float = 0.0,
    clearcoat: float = 0.0,
) -> tuple:
    """Spawn a flat textured quad mesh with explicit UV coordinates and UsdUVTexture shader."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    hx, hy = 0.5 * float(size_xy[0]), 0.5 * float(size_xy[1])
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    mesh.CreatePointsAttr([Gf.Vec3f(-hx, -hy, 0.0), Gf.Vec3f(hx, -hy, 0.0), Gf.Vec3f(hx, hy, 0.0), Gf.Vec3f(-hx, hy, 0.0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([Gf.Vec3f(0.0, 0.0, 1.0)] * 4)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateExtentAttr([Gf.Vec3f(-hx, -hy, 0.0), Gf.Vec3f(hx, hy, 0.0)])

    tex_coords = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.varying)
    tex_coords.Set([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

    xf = UsdGeom.Xformable(mesh.GetPrim())
    t_op = xf.AddTranslateOp()
    rz_op = xf.AddRotateZOp()
    t_op.Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
    rz_op.Set(math.degrees(float(yaw_rad)))

    mat_path = f"{prim_path}/material"
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.55, 0.55, 0.55))
    if clearcoat > 0.0:
        shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
        shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.18)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    st_input = mat.CreateInput("frame:stPrimvarName", Sdf.ValueTypeNames.Token)
    st_input.Set("st")
    st_reader = UsdShade.Shader.Define(stage, f"{mat_path}/st_reader")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).ConnectToSource(st_input)

    diff_tex = UsdShade.Shader.Define(stage, f"{mat_path}/diffuse_texture")
    diff_tex.CreateIdAttr("UsdUVTexture")
    diff_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(albedo_path))
    diff_tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    diff_tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
    diff_tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(diff_tex.ConnectableAPI(), "rgb")

    if roughness_path is not None:
        r_tex = UsdShade.Shader.Define(stage, f"{mat_path}/roughness_texture")
        r_tex.CreateIdAttr("UsdUVTexture")
        r_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(roughness_path))
        r_tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        r_tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
        r_tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(r_tex.ConnectableAPI(), "r")
    else:
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness_val))

    mesh.GetPrim().ApplyAPI(UsdShade.MaterialBindingAPI)
    UsdShade.MaterialBindingAPI(mesh).Bind(mat)
    return mesh.GetPrim(), t_op, rz_op


def _spawn_tube_cable(
    stage,
    prim_path: str,
    points: list[tuple[float, float, float]],
    radius: float = 0.0045,
    color: tuple[float, float, float] = (0.015, 0.016, 0.018),
    roughness: float = 0.30,
) -> None:
    """Author a smooth non-colliding tubular cable mesh swept along a 3D polyline."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    pts = [np.asarray(p, dtype=np.float64) for p in points]
    sides = 8
    verts = []
    for idx, p in enumerate(pts):
        if idx == 0:
            tan = pts[1] - pts[0]
        elif idx == len(pts) - 1:
            tan = pts[-1] - pts[-2]
        else:
            tan = pts[idx + 1] - pts[idx - 1]
        tan /= max(np.linalg.norm(tan), 1e-8)
        ref = np.array([0.0, 0.0, 1.0]) if abs(tan[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(ref, tan)
        u /= np.linalg.norm(u)
        v = np.cross(tan, u)
        for s_i in range(sides):
            ang = 2.0 * math.pi * s_i / sides
            offset_p = p + radius * (math.cos(ang) * u + math.sin(ang) * v)
            verts.append(Gf.Vec3f(float(offset_p[0]), float(offset_p[1]), float(offset_p[2])))

    counts = []
    indices = []
    for seg in range(len(pts) - 1):
        b0 = seg * sides
        b1 = (seg + 1) * sides
        for s_i in range(sides):
            sn = (s_i + 1) % sides
            counts.append(3)
            indices.extend([b0 + s_i, b1 + s_i, b1 + sn])
            counts.append(3)
            indices.extend([b0 + s_i, b1 + sn, b0 + sn])

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    mesh.CreatePointsAttr(Vt.Vec3fArray(verts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))

    mat_path = f"{prim_path}/CableMat"
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.05)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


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


def _spawn_bin(stage, prim_prefix: str, spec: dict, with_euro_rim: bool = False) -> None:
    """Spawn an open-top static bin (floor + 4 walls + optional flanged Euro rim) under one Xform.

    The parts are laid out in the bin's own frame (origin at its xy centre); `_set_bin_pose` then moves/turns the whole
    bin, so each episode can place it slightly differently.
    """
    from pxr import Gf, UsdGeom

    root = UsdGeom.Xform.Define(stage, prim_prefix)
    xf = UsdGeom.Xformable(root.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(float(spec["center"][0]), float(spec["center"][1]), 0.0))
    xf.AddRotateZOp().Set(0.0)

    color = tuple(float(c) for c in spec["color"])
    rim_col = tuple(min(1.0, c + 0.04) for c in color)
    for name, size, pos in sl.bin_parts(spec, with_euro_rim):
        is_rim = name.startswith("rim_")
        _spawn_static_cuboid(
            f"{prim_prefix}/{name}",
            size,
            pos,
            rim_col if is_rim else color,
            roughness=0.26 if is_rim else (0.28 if with_euro_rim else 0.22),
            collide=True,
        )

    if with_euro_rim:
        ix, iy, iz = (float(v) for v in spec["inner_size"])
        rw = float(spec.get("rim_width", 0.016))
        z0 = float(spec["center"][2])
        # Dark recessed stacking pockets flush along the top lip (matching Euro box)
        slot_z = z0 + iz + 0.0004
        slot_col = (0.045, 0.048, 0.055)
        _spawn_static_cuboid(f"{prim_prefix}/slot_py", (0.007, 0.018, 0.001), (0.0, 0.5 * (iy + rw), slot_z), slot_col, collide=False)
        _spawn_static_cuboid(f"{prim_prefix}/slot_ny", (0.007, 0.018, 0.001), (0.0, -0.5 * (iy + rw), slot_z), slot_col, collide=False)
        for i, sy in enumerate((-0.09, 0.09)):
            _spawn_static_cuboid(f"{prim_prefix}/slot_pxwall_{i}", (0.018, 0.007, 0.001), (0.5 * (ix + rw), sy, slot_z), slot_col, collide=False)
            _spawn_static_cuboid(f"{prim_prefix}/slot_nxwall_{i}", (0.018, 0.007, 0.001), (-0.5 * (ix + rw), sy, slot_z), slot_col, collide=False)


def _set_bin_pose(stage, prim_prefix: str, x: float, y: float, yaw: float) -> None:
    """Move/turn a bin spawned by `_spawn_bin` (static colliders and visuals move together)."""
    from pxr import Gf, UsdGeom

    ops = UsdGeom.Xformable(stage.GetPrimAtPath(prim_prefix)).GetOrderedXformOps()
    ops[0].Set(Gf.Vec3d(float(x), float(y), 0.0))
    ops[1].Set(math.degrees(float(yaw)))


def _spawn_cell_environment(stage, layout: dict, textures: dict[str, Path]) -> None:
    """Spawn white acrylic worktop, textured crate/table overlays, bolts, Jetson, cables, and camera mast."""
    tbl = layout["table"]
    tx, ty, tz = (float(v) for v in tbl["center"])
    sx, sy, sz = (float(v) for v in tbl["size"])
    tcol = tuple(float(c) for c in tbl["color"])

    # Primary white acrylic worktop with top surface at tz (0.0 m)
    _spawn_static_cuboid("/World/Table", (sx, sy, sz), (tx, ty, tz - 0.5 * sz), tcol, roughness=0.24, collide=True)
    # Procedural scuffed acrylic albedo + roughness quad flush on table surface
    _spawn_textured_quad(
        stage,
        "/World/TableSurface",
        (sx - 0.004, sy - 0.004),
        (tx, ty, tz + 0.0003),
        0.0,
        textures["table_albedo"],
        roughness_path=textures["table_rough"],
        clearcoat=0.25,
    )
    # Procedural molded polypropylene texture flush on source crate inner floor
    crate = layout["source_crate"]
    ccx, ccy, cz0 = (float(v) for v in crate["center"])
    cix, ciy, _ = (float(v) for v in crate["inner_size"])
    cft = float(crate["floor_thickness"])
    _spawn_textured_quad(
        stage,
        "/World/Bins/SourceCrate/floor_tex",
        (cix - 0.002, ciy - 0.002),
        (0.0, 0.0, cz0 + cft + 0.0003),
        0.0,
        textures["crate_albedo"],
        roughness_path=textures["crate_rough"],
    )

    # 4 metallic hex screw heads along the front/edge of the acrylic sheet
    for i, (bx, by) in enumerate(((0.565, -0.625), (0.565, -0.260), (0.565, 0.115), (0.20, -0.630))):
        _spawn_static_cylinder(
            f"/World/TableBolt_{i}", 0.004, 0.002, (bx, by, tz + 0.0008), (0.65, 0.67, 0.70), metallic=0.92, roughness=0.16
        )

    # Lower white table/pedestal extending forward under the camera mast
    _spawn_static_cuboid("/World/FrontPedestal", (0.42, 0.74, 0.04), (0.80, -0.25, -0.045), (0.82, 0.83, 0.85), roughness=0.28, collide=False)
    # Warm tan workshop floor visible on the margins
    _spawn_static_cuboid("/World/WorkshopFloor", (4.0, 4.0, 0.04), (0.0, 0.0, -0.82), (0.52, 0.44, 0.34), roughness=0.80, collide=False)

    props = layout.get("props", {})
    if "jetson" in props:
        j_cfg = props["jetson"]
        jx, jy, jz = (float(v) for v in j_cfg["center"])
        j_rot = _yaw_to_xyzw(math.radians(float(j_cfg.get("yaw_deg", 0.0))))
        _spawn_static_cuboid("/World/Props/JetsonBody", (0.105, 0.105, 0.032), (jx, jy, jz + 0.016), (0.032, 0.034, 0.038), roughness=0.30, metallic=0.35, collide=False, rot=j_rot)
        _spawn_static_cylinder("/World/Props/JetsonFan", 0.024, 0.004, (jx, jy, jz + 0.033), (0.02, 0.02, 0.024), roughness=0.35, metallic=0.15, collide=False)
        _spawn_static_cuboid("/World/Props/JetsonPorts", (0.025, 0.070, 0.024), (jx - 0.038, jy + 0.015, jz + 0.018), (0.72, 0.74, 0.78), roughness=0.18, metallic=0.92, collide=False, rot=j_rot)
        _spawn_static_cuboid("/World/Props/JetsonLED", (0.008, 0.008, 0.006), (jx - 0.040, jy - 0.030, jz + 0.034), (0.08, 0.90, 0.18), roughness=0.20, collide=False, rot=j_rot)

    # Persistent black power/data cables matching cam2_live.jpg
    _spawn_tube_cable(
        stage,
        "/World/Props/CableJetsonToArm",
        [(0.24, 0.02, 0.016), (0.20, -0.02, 0.014), (0.12, -0.02, 0.018), (0.05, 0.01, 0.04)],
        radius=0.0045,
    )
    _spawn_tube_cable(
        stage,
        "/World/Props/CableFrontFloor",
        [(0.59, -0.34, -0.020), (0.66, -0.44, -0.022), (0.76, -0.43, -0.022), (0.85, -0.48, -0.022)],
        radius=0.0040,
    )

    if "camera_mast" in props:
        m_cfg = props["camera_mast"]
        mx, my, mz = (float(v) for v in m_cfg["pos"])
        msx, msy, msz = (float(v) for v in m_cfg["size"])
        actual_h = min(msz, 0.66)
        _spawn_static_cuboid("/World/Props/CameraMast", (msx, msy, actual_h), (mx, my, mz + 0.5 * actual_h), (0.48, 0.50, 0.54), roughness=0.20, metallic=0.85, collide=False)
        _spawn_static_cuboid("/World/Props/CameraMastGroove", (msx + 0.002, 0.008, actual_h), (mx, my, mz + 0.5 * actual_h), (0.14, 0.15, 0.16), roughness=0.35, collide=False)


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
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.28)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.10)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


# Visual finger state shared by `_spawn_visual_gripper` and `_set_gripper_visual`:
# the slide of each finger from its closed pose is `half_width + slide_offset`, at height `z` on the flange axis.
_GRIPPER_VIS = {"z": 0.0, "half_open": 0.0473, "half_closed": 0.0004, "slide_offset": 0.0}


def _spawn_openarm_gripper(stage, grp_root: str, gcfg: dict, tool_offset_m: float) -> tuple:
    """OpenArm parallel-link gripper (Enactic, Apache-2.0) from the USD parts made by
    scripts/convert_openarm_gripper.py: adapter plate, motor, hand, two sliding fingers.

    The parts are in the HAND frame (z = approach axis, y = opening axis). The hand's origin sits
    `tool_offset_m - finger_tip_z` along the flange z axis, so the closed fingertips are at the cell's TCP; the motor's
    top face then sits at `hand_z + motor_top_z` and an adapter plate fills the gap up to the UR3 flange (z = 0).
    """
    from pxr import Gf, UsdGeom

    assets = Path(gcfg["assets_dir"])
    info = json.loads((assets / "openarm_gripper.json").read_text())
    hand_z = tool_offset_m - float(info["finger_tip_z_m"])
    adapter_h = hand_z + float(info["motor_top_z_m"])  # flange face -> motor top face
    if adapter_h < 0.0:
        raise ValueError(
            f"tool_offset_m {tool_offset_m} is shorter than the OpenArm gripper ({info['motor_top_to_tip_m']} m "
            "motor top to fingertips): the motor would stick into the UR3 wrist"
        )
    if adapter_h > 0.0:
        _spawn_static_cylinder(
            f"{grp_root}/adapter", float(gcfg.get("adapter_radius_m", 0.032)), adapter_h, (0.0, 0.0, 0.5 * adapter_h),
            (0.30, 0.31, 0.33), metallic=0.90, roughness=0.30,
        )

    body = UsdGeom.Xform.Define(stage, f"{grp_root}/body")
    UsdGeom.Xformable(body).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, hand_z))
    for part in ("motor", "hand"):
        xf = UsdGeom.Xform.Define(stage, f"{grp_root}/body/{part}")
        xf.GetPrim().GetReferences().AddReference(str(assets / f"openarm_{part}.usd"))

    ops = []
    for side in ("left", "right"):
        xf = UsdGeom.Xform.Define(stage, f"{grp_root}/finger_{side}")
        ops.append(xf.AddTranslateOp())
        mesh = UsdGeom.Xform.Define(stage, f"{grp_root}/finger_{side}/mesh")
        mesh.GetPrim().GetReferences().AddReference(str(assets / f"openarm_finger_{side}.usd"))

    _GRIPPER_VIS.update(
        z=hand_z,
        half_open=0.5 * float(gcfg.get("open_width_m", 0.0946)),
        half_closed=0.5 * float(gcfg.get("closed_width_m", 0.0007)),
        # the closed finger's inner face is at y = -closed_inner_y (just past the centre): slide from there
        slide_offset=-float(info["finger_closed_inner_y_m"]),
    )
    ops[0].Set(Gf.Vec3d(0.0, _GRIPPER_VIS["half_open"] + _GRIPPER_VIS["slide_offset"], hand_z))
    ops[1].Set(Gf.Vec3d(0.0, -(_GRIPPER_VIS["half_open"] + _GRIPPER_VIS["slide_offset"]), hand_z))
    return ops[0], ops[1]


def _spawn_visual_gripper(
    stage, wrist_prim_path: str, wr_cfg: dict, layout: dict | None = None, tool_offset_m: float = 0.1773
) -> tuple:
    """Attach the gripper + wrist camera bracket under `wrist_3_link`.

    `layout["gripper"]["model"] == "openarm_parallel_link"` uses the OpenArm CAD (the cell's real gripper);
    otherwise the old hand-modelled Damiao placeholder is built.
    """
    from pxr import Gf, UsdGeom

    grp_root = f"{wrist_prim_path}/gripper"
    UsdGeom.Xform.Define(stage, grp_root)

    # Sleek matte-black L-shaped wrist camera bracket along +X_flange; camera housing sits STRICTLY BEHIND cam_wrist!
    cam_pos = tuple(float(v) for v in wr_cfg["pos"])
    _spawn_static_cuboid(f"{grp_root}/cam_arm", (0.072, 0.026, 0.012), (0.054, 0.0, -0.002), (0.018, 0.019, 0.022), roughness=0.32, metallic=0.08, collide=False)
    _spawn_static_cuboid(f"{grp_root}/cam_head", (0.026, 0.038, 0.018), (cam_pos[0], cam_pos[1], cam_pos[2] - 0.016), (0.015, 0.016, 0.019), roughness=0.30, metallic=0.12, collide=False)

    gcfg = (layout or {}).get("gripper") or {}
    if gcfg.get("model") == "openarm_parallel_link":
        return _spawn_openarm_gripper(stage, grp_root, gcfg, tool_offset_m)

    # --- placeholder: hand-modelled Damiao gripper (tool flange at z=0, tool +Z points toward TCP) ---
    _spawn_static_cylinder(f"{grp_root}/collar", 0.032, 0.018, (0.0, 0.0, 0.009), (0.42, 0.44, 0.48), metallic=0.92, roughness=0.18)
    _spawn_static_cuboid(f"{grp_root}/palm", (0.042, 0.064, 0.064), (0.0, 0.0, 0.052), (0.016, 0.018, 0.022), roughness=0.28, metallic=0.12, collide=False)
    _spawn_static_cylinder(f"{grp_root}/motor_drum", 0.026, 0.048, (0.0, 0.032, 0.054), (0.62, 0.64, 0.68), metallic=0.94, roughness=0.15)
    _spawn_static_cuboid(f"{grp_root}/alu_block", (0.046, 0.030, 0.048), (0.0, -0.028, 0.060), (0.66, 0.68, 0.72), metallic=0.92, roughness=0.16, collide=False)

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

    g = float(np.clip(grip_norm, 0.0, 1.0))
    v = _GRIPPER_VIS
    slide = v["half_open"] * (1.0 - g) + v["half_closed"] * g + v["slide_offset"]
    left_op.Set(Gf.Vec3d(0.0, slide, v["z"]))
    right_op.Set(Gf.Vec3d(0.0, -slide, v["z"]))


def _spawn_overhead_rect_lights(stage, layout: dict) -> list[dict]:
    """Spawn overhead ceiling RectLight panels for realistic metallic glare and acrylic hotspots."""
    from pxr import Gf, UsdGeom, UsdLux

    lcfg = layout.get("lighting", {})
    fixed_int = float(lcfg.get("rect_intensity_fixed", 2600.0))
    specs = [
        ("/World/CeilingLight_0", (0.25, -0.05, 1.55), (0.90, 0.35)),
        ("/World/CeilingLight_1", (0.35, -0.50, 1.65), (0.85, 0.35)),
    ]
    handles = []
    for path, base_pos, (w, h) in specs:
        rect = UsdLux.RectLight.Define(stage, path)
        rect.CreateWidthAttr(w)
        rect.CreateHeightAttr(h)
        rect.CreateIntensityAttr(fixed_int)
        rect.CreateColorAttr(Gf.Vec3f(1.0, 0.99, 0.97))
        xf = UsdGeom.Xformable(rect.GetPrim())
        t_op = xf.AddTranslateOp()
        rz_op = xf.AddRotateZOp()
        t_op.Set(Gf.Vec3d(*base_pos))
        rz_op.Set(0.0)
        handles.append({"prim": rect.GetPrim(), "t_op": t_op, "rz_op": rz_op, "base_pos": base_pos})
    return handles


def _spawn_clutter_props(stage, layout: dict, textures: dict[str, Path]) -> dict:
    """Spawn tabletop printed cards and mutable non-colliding peripheral clutter meshes."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    ch_prim, ch_t, ch_rz = _spawn_textured_quad(
        stage,
        "/World/Clutter/CharucoCard",
        (0.18, 0.24),
        (-0.08, -0.22, 0.0006),
        0.0,
        textures["charuco"],
        roughness_val=0.42,
    )
    fg_prim, fg_t, fg_rz = _spawn_textured_quad(
        stage,
        "/World/Clutter/ForgisCard",
        (0.16, 0.22),
        (-0.08, -0.51, 0.0006),
        math.radians(-28.0),
        textures["forgis"],
        roughness_val=0.40,
    )

    num_props = int(layout.get("clutter", {}).get("num_props", 6))
    props = []
    for i in range(num_props):
        path = f"/World/Clutter/prop_{i}"
        xf = UsdGeom.Xform.Define(stage, path)
        t_op = xf.AddTranslateOp()
        rz_op = xf.AddRotateZOp()
        s_op = xf.AddScaleOp()
        if i % 2 == 0:
            geom = UsdGeom.Cube.Define(stage, f"{path}/shape")
            geom.CreateSizeAttr(1.0)
        else:
            geom = UsdGeom.Cylinder.Define(stage, f"{path}/shape")
            geom.CreateRadiusAttr(0.5)
            geom.CreateHeightAttr(1.0)
        mat = UsdShade.Material.Define(stage, f"{path}/Mat")
        shader = UsdShade.Shader.Define(stage, f"{path}/Mat/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        diff_in = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        diff_in.Set(Gf.Vec3f(0.25, 0.15, 0.30))
        rough_in = shader.CreateInput("roughness", Sdf.ValueTypeNames.Float)
        rough_in.Set(0.45)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.05)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        geom.GetPrim().ApplyAPI(UsdShade.MaterialBindingAPI)
        UsdShade.MaterialBindingAPI(geom.GetPrim()).Bind(mat)
        props.append(
            {
                "prim": xf.GetPrim(),
                "t_op": t_op,
                "rz_op": rz_op,
                "s_op": s_op,
                "diff_in": diff_in,
                "rough_in": rough_in,
            }
        )

    return {
        "charuco": (ch_prim, ch_t, ch_rz),
        "forgis": (fg_prim, fg_t, fg_rz),
        "props": props,
    }


def _set_clutter_visibility(prim, visible: bool) -> None:
    from pxr import UsdGeom

    UsdGeom.Imageable(prim).GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible)


def _randomize_clutter(stage, rng: np.random.Generator, layout: dict, clutter: dict, fixed: bool = False) -> None:
    """Place tabletop cards and peripheral distractors safely outside the UR3 + crate + bin zone."""
    from pxr import Gf

    ch_prim, ch_t, ch_rz = clutter["charuco"]
    fg_prim, fg_t, fg_rz = clutter["forgis"]
    enabled = bool(layout.get("clutter", {}).get("enabled", True))

    if fixed or not enabled:
        ch_t.Set(Gf.Vec3d(-0.08, -0.22, 0.0006))
        ch_rz.Set(0.0)
        _set_clutter_visibility(ch_prim, True)
        fg_t.Set(Gf.Vec3d(-0.08, -0.51, 0.0006))
        fg_rz.Set(-28.0)
        _set_clutter_visibility(fg_prim, False)
        fixed_specs = [
            (True, (-0.08, -0.74, -0.02), 18.0, (0.20, 0.16, 0.09), (0.38, 0.04, 0.36)),
            (True, (0.72, -0.72, -0.35), -15.0, (0.14, 0.12, 0.08), (0.48, 0.16, 0.03)),
        ]
        for idx, p in enumerate(clutter["props"]):
            if idx < len(fixed_specs):
                vis, pos, rz, sc, col = fixed_specs[idx]
                p["t_op"].Set(Gf.Vec3d(*pos))
                p["rz_op"].Set(rz)
                p["s_op"].Set(Gf.Vec3f(*sc))
                p["diff_in"].Set(Gf.Vec3f(*col))
                _set_clutter_visibility(p["prim"], vis)
            else:
                _set_clutter_visibility(p["prim"], False)
        return

    _set_clutter_visibility(ch_prim, bool(rng.random() < 0.75))
    ch_t.Set(Gf.Vec3d(float(rng.uniform(-0.12, -0.04)), float(rng.uniform(-0.29, -0.17)), 0.0006))
    ch_rz.Set(float(rng.uniform(-20.0, 20.0)))

    _set_clutter_visibility(fg_prim, bool(rng.random() < 0.70))
    fg_t.Set(Gf.Vec3d(float(rng.uniform(-0.12, 0.05)), float(rng.uniform(-0.55, -0.47)), 0.0006))
    fg_rz.Set(float(rng.uniform(-55.0, 15.0)))

    # 3 peripheral distractor zones strictly clear of the crate/bins/UR3 workspace
    palette = [
        (0.38, 0.05, 0.36),  # jacket magenta
        (0.50, 0.16, 0.03),  # tool orange
        (0.06, 0.07, 0.08),  # matte black box/spool
        (0.28, 0.26, 0.22),  # cardboard beige
        (0.04, 0.16, 0.34),  # dark navy
        (0.10, 0.28, 0.12),  # workshop green
    ]
    for idx, p in enumerate(clutter["props"]):
        vis = bool(rng.random() < 0.65)
        _set_clutter_visibility(p["prim"], vis)
        if not vis:
            continue
        zone = int(rng.integers(0, 3))
        if zone == 0:  # left floor margin beyond acrylic edge
            sx, sy, sz = float(rng.uniform(0.06, 0.18)), float(rng.uniform(0.06, 0.16)), float(rng.uniform(0.03, 0.09))
            px, py, pz = float(rng.uniform(-0.10, 0.58)), float(rng.uniform(-0.88, -0.68)), float(rng.uniform(-0.35, -0.05))
        elif zone == 1:  # left tabletop margin beside crate
            sx, sy, sz = float(rng.uniform(0.04, 0.08)), float(rng.uniform(0.04, 0.09)), float(rng.uniform(0.02, 0.045))
            px, py, pz = float(rng.uniform(0.14, 0.50)), float(rng.uniform(-0.58, -0.49)), 0.5 * sz
        else:  # right floor / table margin beyond Jetson & crate
            sx, sy, sz = float(rng.uniform(0.05, 0.14)), float(rng.uniform(0.05, 0.14)), float(rng.uniform(0.025, 0.07))
            px, py, pz = float(rng.uniform(-0.08, 0.54)), float(rng.uniform(0.17, 0.35)), float(rng.uniform(-0.20, 0.0))
        p["t_op"].Set(Gf.Vec3d(px, py, pz))
        p["rz_op"].Set(float(rng.uniform(-180.0, 180.0)))
        p["s_op"].Set(Gf.Vec3f(sx, sy, sz))
        base_col = palette[int(rng.integers(0, len(palette)))]
        tint = np.clip(np.array(base_col) * rng.uniform(0.8, 1.2, size=3), 0.01, 0.85)
        p["diff_in"].Set(Gf.Vec3f(float(tint[0]), float(tint[1]), float(tint[2])))
        p["rough_in"].Set(float(rng.uniform(0.25, 0.65)))


def _set_dome_yaw(dome_prim, yaw_deg: float) -> None:
    """Rotate DomeLight HDRI safely regardless of existing XformOp type."""
    from pxr import Gf, UsdGeom

    xf = UsdGeom.Xformable(dome_prim)
    rad = math.radians(float(yaw_deg))
    for op in xf.GetOrderedXformOps():
        op_type = op.GetOpType()
        if op_type == UsdGeom.XformOp.TypeOrient:
            q = Gf.Quatf(math.cos(0.5 * rad), 0.0, 0.0, math.sin(0.5 * rad))
            op.Set(q if op.GetPrecision() == UsdGeom.XformOp.PrecisionFloat else Gf.Quatd(q))
            return
        if op_type == UsdGeom.XformOp.TypeRotateZ:
            op.Set(float(yaw_deg))
            return
        if op_type == UsdGeom.XformOp.TypeRotateXYZ:
            op.Set(Gf.Vec3d(0.0, 0.0, float(yaw_deg)) if op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble else Gf.Vec3f(0.0, 0.0, float(yaw_deg)))
            return
    xf.AddRotateZOp().Set(float(yaw_deg))


def _randomize_lighting(stage, rng: np.random.Generator, layout: dict, rect_lights: list[dict], fixed: bool = False) -> None:
    from pxr import Gf, UsdLux

    lcfg = layout.get("lighting", {})
    dome = stage.GetPrimAtPath("/World/DomeLight")
    if dome.IsValid():
        light = UsdLux.DomeLight(dome)
        d_lo, d_hi = lcfg.get("dome_intensity_range", [700.0, 1050.0])
        d_fix = float(lcfg.get("dome_intensity_fixed", 850.0))
        light.GetIntensityAttr().Set(d_fix if fixed else float(rng.uniform(d_lo, d_hi)))
        tint = np.array([1.0, 1.0, 1.0]) if fixed else rng.uniform(0.94, 1.04, size=3)
        light.GetColorAttr().Set(Gf.Vec3f(float(tint[0]), float(tint[1]), float(tint[2])))
        _set_dome_yaw(dome, 35.0 if fixed else float(rng.uniform(0.0, 360.0)))

    r_lo, r_hi = lcfg.get("rect_intensity_range", [1800.0, 3600.0])
    r_fix = float(lcfg.get("rect_intensity_fixed", 2600.0))
    for rh in rect_lights:
        rl = UsdLux.RectLight(rh["prim"])
        rl.GetIntensityAttr().Set(r_fix if fixed else float(rng.uniform(r_lo, r_hi)))
        bx, by, bz = rh["base_pos"]
        if fixed:
            rl.GetColorAttr().Set(Gf.Vec3f(1.0, 0.99, 0.97))
            rh["t_op"].Set(Gf.Vec3d(bx, by, bz))
            rh["rz_op"].Set(0.0)
        else:
            warmth = float(rng.uniform(-0.05, 0.05))
            rl.GetColorAttr().Set(Gf.Vec3f(1.0 + max(0.0, warmth), 0.98, 1.0 - warmth))
            rh["t_op"].Set(
                Gf.Vec3d(
                    bx + float(rng.uniform(-0.22, 0.22)),
                    by + float(rng.uniform(-0.22, 0.22)),
                    bz + float(rng.uniform(-0.15, 0.15)),
                )
            )
            rh["rz_op"].Set(float(rng.uniform(-35.0, 35.0)))

    dist = stage.GetPrimAtPath("/World/DistantLight")
    if dist.IsValid():
        light = UsdLux.DistantLight(dist)
        s_lo, s_hi = lcfg.get("distant_intensity_range", [300.0, 650.0])
        s_fix = float(lcfg.get("distant_intensity_fixed", 450.0))
        light.GetIntensityAttr().Set(s_fix if fixed else float(rng.uniform(s_lo, s_hi)))


def _randomize_materials(stage, rng: np.random.Generator, block_meta: list[dict], layout: dict, fixed: bool = False) -> None:
    """Jitter block & bin shader roughness and subtle diffuse tint from fixed base albedos."""
    from pxr import Gf, Usd, UsdShade

    base_housing = {
        "blue": (np.array([0.015, 0.075, 0.26]), 0.24),
        "black": (np.array([0.011, 0.012, 0.014]), 0.26),
        "beige": (np.array([0.42, 0.36, 0.25]), 0.30),
    }
    for meta in block_meta:
        shader_prim = stage.GetPrimAtPath(f"/World/envs/env_0/{meta['name']}/looks/housing_mat/Shader")
        if not shader_prim.IsValid():
            continue
        shader = UsdShade.Shader(shader_prim)
        base_rgb, base_rough = base_housing[meta["color"]]
        if fixed:
            rgb, rough = base_rgb, base_rough
        else:
            rgb = np.clip(base_rgb * rng.uniform(0.88, 1.12, size=3), 0.005, 0.85)
            rough = float(np.clip(base_rough + rng.uniform(-0.07, 0.09), 0.12, 0.45))
        diff_in = shader.GetInput("diffuseColor")
        if diff_in:
            diff_in.Set(Gf.Vec3f(float(rgb[0]), float(rgb[1]), float(rgb[2])))
        rough_in = shader.GetInput("roughness")
        if rough_in:
            rough_in.Set(rough)

    bin_bases = [
        ("/World/Bins/KitBin", np.array(layout["kit_bin"]["color"], dtype=np.float64), 0.22),
        ("/World/Bins/RejectBin", np.array(layout["reject_bin"]["color"], dtype=np.float64), 0.22),
        ("/World/Bins/SourceCrate", np.array(layout["source_crate"]["color"], dtype=np.float64), 0.28),
    ]
    for prefix, base_col, base_r in bin_bases:
        col = base_col if fixed else np.clip(base_col * rng.uniform(0.88, 1.12, size=3), 0.005, 0.80)
        rough = base_r if fixed else float(np.clip(base_r + rng.uniform(-0.06, 0.08), 0.14, 0.45))
        for part in ("floor", "wall_px", "wall_nx", "wall_py", "wall_ny"):
            mat_parent = stage.GetPrimAtPath(f"{prefix}/{part}")
            if not mat_parent.IsValid():
                continue
            for desc in Usd.PrimRange(mat_parent):
                if desc.GetTypeName() == "Shader":
                    sh = UsdShade.Shader(desc)
                    d_in = sh.GetInput("diffuseColor")
                    r_in = sh.GetInput("roughness")
                    if d_in:
                        d_in.Set(Gf.Vec3f(float(col[0]), float(col[1]), float(col[2])))
                    if r_in:
                        r_in.Set(rough)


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


# Tool yaw of the start pose (matches the calibrated home pose: tool +x pointing back along -x/-y).
YAW_HOME = math.atan2(-0.948, -0.314)


def _plan_pick_and_lift(
    q_start: np.ndarray,
    offset: np.ndarray,
    block_pose7: np.ndarray,
    block_meta: dict,
    layout: dict,
    grasp_yaw: float,
    pinch: str = "width",
) -> tuple[list[tuple[np.ndarray, float]], float] | None:
    """Joint-space pick-and-lift for `block_pose7`: start -> above block -> down -> close -> straight up. None if unreachable."""
    bx, by, bz = (float(v) for v in block_pose7[:3])
    max_reach_r = float(layout["blocks"].get("max_reach_r", 0.48))
    r = math.hypot(bx, by)
    if r > max_reach_r or bz < 0.005:
        return None

    R_grasp = _tool_down_R(grasp_yaw)
    pre_z, grasp_z = sl.grasp_heights(block_pose7, r)
    lift_z = float(layout.get("lift", {}).get("height_m", 0.19))
    pre_pos = np.array([bx, by, pre_z])
    grasp_pos = np.array([bx, by, grasp_z])
    lift_pos = np.array([bx, by, lift_z])

    q_pre, err1, sig1 = _solve_ik(q_start, offset, pre_pos, R_grasp)
    q_grasp, err2, sig2 = _solve_ik(q_pre, offset, grasp_pos, R_grasp)
    q_lift, err3, sig3 = _solve_ik(q_grasp, offset, lift_pos, R_grasp)

    max_err = max(err1, err2, err3)
    min_sig = min(sig1, sig2, sig3)
    if max_err > 0.006 or min_sig < 0.015:
        return None

    # Normalized close width calibrated to the OpenArm gripper: open = 94.6 mm, closed = 0.7 mm
    block_w = float(block_meta["size_m"][1] if pinch == "width" else block_meta["size_m"][0])
    g_grasp = float(np.clip((0.0946 - (block_w - 0.004)) / (0.0946 - 0.0007), 0.45, 0.85))

    traj: list[tuple[np.ndarray, float]] = []
    for _ in range(3):
        traj.append((q_start.copy(), 0.0))
    traj.extend(_interp_segment(q_start, q_pre, 0.0, 0.0, 24))
    traj.extend(_interp_segment(q_pre, q_grasp, 0.0, 0.0, 16))
    traj.extend(_interp_segment(q_grasp, q_grasp, 0.0, g_grasp, 10))
    traj.extend(_interp_segment(q_grasp, q_lift, g_grasp, g_grasp, 26))
    traj.extend(_interp_segment(q_lift, q_lift, g_grasp, g_grasp, 4))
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
    wr_ren_w = int(wr_cfg.get("render_width", wr_w))
    wr_ren_h = int(wr_cfg.get("render_height", wr_h))
    wr_fl = float(wr_cfg["focal_length"])
    wr_ap = float(wr_cfg.get("horizontal_aperture", 20.955))
    wr_fx = float(wr_cfg.get("fx", 330.0))
    wr_fy = float(wr_cfg.get("fy", wr_fx))
    wr_cx = float(wr_cfg.get("cx", 0.5 * wr_w))
    wr_cy = float(wr_cfg.get("cy", 0.5 * wr_h))
    wr_k1 = float(wr_cfg.get("k1", -0.295))
    wr_k2 = float(wr_cfg.get("k2", 0.055))
    wr_k1_jitter = float(wr_cfg.get("k1_jitter", 0.0))
    wr_k2_jitter = float(wr_cfg.get("k2_jitter", 0.0))
    wr_fx_jitter = float(wr_cfg.get("fx_jitter", 0.0))
    wr_rot = _wrist_cam_xyzw(
        float(wr_cfg.get("tilt_deg", 9.5)),
        roll_deg=float(wr_cfg.get("roll_deg", 0.0)),
    )

    light_cfg = layout.get("lighting", {})
    hdri_path = light_cfg.get("hdri_path")
    hdri_file = str(hdri_path) if hdri_path and Path(str(hdri_path)).is_file() else None
    tex_dir = Path(layout.get("textures_dir", "/workspace/assets/textures"))
    textures = _ensure_scene_textures(tex_dir)

    @configclass
    class KittingSceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(
            prim_path="/World/defaultGroundPlane",
            spawn=sim_utils.GroundPlaneCfg(),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.84)),
        )
        dome_light = AssetBaseCfg(
            prim_path="/World/DomeLight",
            spawn=sim_utils.DomeLightCfg(
                intensity=float(light_cfg.get("dome_intensity_fixed", 850.0)),
                color=(1.0, 1.0, 1.0),
                texture_file=hdri_file,
                texture_format="latlong",
            ),
        )
        distant_light = AssetBaseCfg(
            prim_path="/World/DistantLight",
            spawn=sim_utils.DistantLightCfg(
                intensity=float(light_cfg.get("distant_intensity_fixed", 450.0)),
                color=(1.0, 0.99, 0.97),
                angle=2.5,
            ),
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
            height=wr_ren_h,
            width=wr_ren_w,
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

        bin_prims = {
            "source_crate": "/World/Bins/SourceCrate",
            "kit_bin": "/World/Bins/KitBin",
            "reject_bin": "/World/Bins/RejectBin",
        }
        for name, prim in bin_prims.items():
            _spawn_bin(sim.stage, prim, layout[name], with_euro_rim=(name == "source_crate"))
        _spawn_cell_environment(sim.stage, layout, textures)
        rect_lights = _spawn_overhead_rect_lights(sim.stage, layout)
        clutter = _spawn_clutter_props(sim.stage, layout, textures)

        left_op, right_op = _spawn_visual_gripper(
            sim.stage, "/World/envs/env_0/Robot/wrist_3_link", wr_cfg, layout, tool_offset_m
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
            _randomize_lighting(sim.stage, rng, layout, rect_lights, fixed=True)
            _randomize_materials(sim.stage, rng, block_meta, layout, fixed=True)
            _randomize_clutter(sim.stage, rng, layout, clutter, fixed=True)
            wrist_map = _build_brown_conrady_map(
                wr_w, wr_h, wr_ren_w, wr_ren_h, wr_fl, wr_ap, wr_fx, wr_fy, wr_cx, wr_cy, wr_k1, wr_k2
            )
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
            rgb_wr = _apply_wrist_distortion(_extract_rgb(cam_wrist), wrist_map)
            cv2.imwrite(str(out_root / "cam_overhead.jpg"), cv2.cvtColor(rgb_ov, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(out_root / "cam_wrist.jpg"), cv2.cvtColor(rgb_wr, cv2.COLOR_RGB2BGR))
            print(
                f"[OK] pose-check saved to {out_root} "
                f"(ov={rgb_ov.shape} mean={rgb_ov.mean():.1f}, wr={rgb_wr.shape} mean={rgb_wr.mean():.1f})"
            )
            return 0

        generated = 0
        attempts = 0
        max_attempts = max(1, int(args_cli.num_episodes * args_cli.max_attempts_factor))
        clean_frac = float(np.clip(args_cli.clean_fraction, 0.0, 1.0))

        gcfg = layout.get("grasp", {})
        scfg = layout.get("start", {})
        jcfg = layout.get("jumble", {})
        qc_cfg = layout.get("qc", {})
        nominal_boxes = sl.nominal_box_poses(layout)
        crate_nominal_xy = np.array(nominal_boxes["source_crate"][:2], dtype=np.float64)
        sizes_m = np.array([m["size_m"] for m in block_meta], dtype=np.float64)
        rejected_dir = out_root / "rejected"
        episodes_per_scene = max(1, int(args_cli.episodes_per_scene))
        scene_cache: dict | None = None
        report: dict = {
            "attempts": 0,
            "accepted": 0,
            "scenes": 0,
            "accepted_by_color": {},
            "scene_resampled": {},
            "candidate_skipped": {},
            "qc_failed": {},
            "target_rule": "nearest_feasible_to_start",
        }

        t_run0 = time.time()

        def _log(msg: str) -> None:
            print(f"[{time.time() - t_run0:7.1f}s] {msg}", flush=True)

        def _bump(table: dict, why: str) -> None:
            key = re.sub(r"[-+]?\d+(\.\d+)?", "#", why)
            table[key] = table.get(key, 0) + 1

        def _update_assets() -> None:
            # scene.update() also pulls both RTX camera buffers; on steps that are not rendered that is wasted time.
            robot.update(sim_dt)
            blocks.update(sim_dt)

        def _write_blocks(poses_env: np.ndarray) -> None:
            w = poses_env.astype(np.float32).copy()
            w[:, :3] += env_origin[None, :].astype(np.float32)
            blocks.write_body_pose_to_sim_index(body_poses=torch.tensor(w, dtype=torch.float32, device=sim.device).unsqueeze(0))
            blocks.write_body_velocity_to_sim_index(body_velocities=zero_vel_blocks)

        def _read_blocks() -> np.ndarray:
            p = blocks.data.body_link_pose_w.torch[0].cpu().numpy().astype(np.float64).copy()
            p[:, :3] -= env_origin[None, :]
            return p

        def _settle_pile(q_hold_t) -> tuple[int, bool]:
            """Step physics until the pile has stopped moving (or the step budget runs out).

            "Stopped" = between two snapshots 20 steps apart no block moved more than 1 mm or turned more than 1.5 deg.
            (Raw velocity is no good here: stacked thin plates keep a tiny rocking limit cycle that never reaches zero.)
            """
            max_steps = int(jcfg.get("settle_max_steps", 480))
            pos_tol = float(jcfg.get("settle_pos_tol_m", 0.001))
            ang_tol = math.radians(float(jcfg.get("settle_ang_tol_deg", 1.5)))
            every = 20
            prev = None
            still = 0
            for step_i in range(max_steps):
                robot.actuators.target_command.set_position_index(value=q_hold_t)
                scene.write_data_to_sim()
                sim.step(render=False)
                _update_assets()
                if (step_i + 1) % every:
                    continue
                cur = _read_blocks()
                if prev is not None:
                    dp = float(np.max(np.linalg.norm(cur[:, :3] - prev[:, :3], axis=1)))
                    dots = np.abs(np.sum(cur[:, 3:7] * prev[:, 3:7], axis=1)).clip(0.0, 1.0)
                    da = float(np.max(2.0 * np.arccos(dots)))
                    still = still + 1 if (dp < pos_tol and da < ang_tol) else 0
                    if args_cli.save_debug_frames:
                        _log(f"   settle step {step_i + 1}: moved {dp * 1000:.2f} mm, turned {math.degrees(da):.2f} deg per {every} steps")
                    if still >= 2:
                        return step_i + 1, True
                prev = cur
            return max_steps, False

        while generated < args_cli.num_episodes and attempts < max_attempts:
            attempts += 1
            report["attempts"] = attempts
            is_clean = (clean_frac >= 1.0) or (
                clean_frac > 0.0
                and math.floor(generated * clean_frac + 1e-9) > math.floor((generated - 1) * clean_frac + 1e-9)
            )

            # Randomize (or keep nominal for clean episodes) lighting, materials, clutter, optics & overhead jitter
            _randomize_lighting(sim.stage, rng, layout, rect_lights, fixed=is_clean)
            _randomize_materials(sim.stage, rng, block_meta, layout, fixed=is_clean)
            _randomize_clutter(sim.stage, rng, layout, clutter, fixed=is_clean)
            if is_clean:
                wrist_map = _build_brown_conrady_map(
                    wr_w, wr_h, wr_ren_w, wr_ren_h, wr_fl, wr_ap, wr_fx, wr_fy, wr_cx, wr_cy, wr_k1, wr_k2
                )
                ov_eye = ov_base_pos + env_origin
                ov_q = ov_q_xyzw
            else:
                k1_ep = float(np.clip(wr_k1 + rng.uniform(-wr_k1_jitter, wr_k1_jitter), -0.385, -0.25))
                k2_ep = float(np.clip(wr_k2 + rng.uniform(-wr_k2_jitter, wr_k2_jitter), 0.068, 0.098))
                fx_ep = wr_fx + float(rng.uniform(-wr_fx_jitter, wr_fx_jitter))
                fy_ep = wr_fy * (fx_ep / wr_fx)
                wrist_map = _build_brown_conrady_map(
                    wr_w, wr_h, wr_ren_w, wr_ren_h, wr_fl, wr_ap, fx_ep, fy_ep, wr_cx, wr_cy, k1_ep, k2_ep
                )
                ov_eye = ov_base_pos + env_origin + rng.uniform(-0.006, 0.006, size=3)
                ov_tgt = ov_base_tgt + env_origin + rng.uniform(-0.005, 0.005, size=3)
                ov_q = _overhead_cam_xyzw(ov_eye, ov_tgt, roll_rad=float(rng.uniform(-0.015, 0.015)))
            cam_overhead.set_world_poses(
                positions=torch.tensor(ov_eye[None, :], dtype=torch.float32, device=sim.device),
                orientations=torch.tensor(ov_q[None, :], dtype=torch.float32, device=sim.device),
                convention="ros",
            )

            # Start pose: tool above the middle of the source crate (nominal position), pointing down, open gripper
            start_pos = np.array(
                [
                    crate_nominal_xy[0] + rng.uniform(-1, 1) * float(scfg.get("xy_jitter_m", 0.01)),
                    crate_nominal_xy[1] + rng.uniform(-1, 1) * float(scfg.get("xy_jitter_m", 0.01)),
                    float(scfg.get("z_m", 0.19)) + rng.uniform(-1, 1) * float(scfg.get("z_jitter_m", 0.01)),
                ]
            )
            start_yaw = YAW_HOME + float(rng.uniform(-1, 1)) * float(scfg.get("yaw_jitter_rad", 0.05))
            q_init, start_err, _ = _solve_ik(q_home, offset, start_pos, _tool_down_R(start_yaw))
            if start_err > 0.003:
                _bump(report["scene_resampled"], "start pose unreachable")
                continue
            q_init_t = torch.tensor(q_init, dtype=torch.float32, device=sim.device).unsqueeze(0)
            robot.write_joint_position_to_sim_index(position=q_init_t)
            robot.write_joint_velocity_to_sim_index(velocity=zero_vel_robot)
            robot.actuators.target_command.set_position_index(value=q_init_t)
            _set_gripper_visual(left_op, right_op, 0.0)

            if scene_cache is None or not scene_cache["remaining"]:
                scene_cache = None
                # (1) Slightly different position + orientation of the three boxes for every new scene
                box_poses = sl.sample_box_poses(layout, rng)
                for name, prim in bin_prims.items():
                    _set_bin_pose(sim.stage, prim, *box_poses[name])
                crate_pose = box_poses["source_crate"]

                # (2) Real jumble: release the blocks above the crate and let physics settle them into a pile
                settled = None
                settle_steps = 0
                why_bad = "pile never valid"
                for _redrop in range(int(jcfg.get("max_redrops", 3)) + 1):
                    _write_blocks(sl.sample_drop_poses(layout, crate_pose, block_meta, rng))
                    scene.write_data_to_sim()
                    t0 = time.time()
                    settle_steps, calm = _settle_pile(q_init_t)
                    _log(f"attempt {attempts}: pile settled in {settle_steps} steps ({time.time() - t0:.1f}s, calm={calm})")
                    cand_pose = _read_blocks()
                    ok_pile, why_bad = sl.pile_is_valid(layout, crate_pose, cand_pose, block_meta)
                    if ok_pile and calm:
                        settled = cand_pose
                        break
                    if ok_pile and not calm:
                        why_bad = "pile never came to rest"
                if settled is None:
                    _bump(report["scene_resampled"], why_bad)
                    print(f"[WARN] attempt {attempts}: {why_bad}; re-sampling scene.")
                    continue

                # (3)+(4) Which grasps could the real gripper actually do in this pile? One list per colour, in rule
                #         order (nearest block to the start point first); a colour with none is simply not asked for.
                static_obs = sl.bin_obstacles(layout["source_crate"], crate_pose, with_rim=True)
                options_by_color: dict[str, list[dict]] = {}
                for color in args_cli.colors:
                    cands = [i for i, m in enumerate(block_meta) if m["color"] == color]
                    opts, skipped = sl.enumerate_grasps(cands, settled, sizes_m, static_obs, start_pos[:2], YAW_HOME, gcfg)
                    for k, v in skipped.items():
                        report["candidate_skipped"][k] = report["candidate_skipped"].get(k, 0) + v
                    if opts:
                        options_by_color[color] = opts
                report["scenes"] += 1
                _log(f"attempt {attempts}: graspable options per colour: { {c: len(o) for c, o in options_by_color.items()} }")
                if not options_by_color:
                    _bump(report["scene_resampled"], "no graspable block of any colour")
                    if args_cli.save_debug_frames:
                        np.savez(out_root / f"debug_pile_att{attempts:02d}.npz", settled=settled, crate_pose=np.array(crate_pose),
                                 colors=np.array([m["color"] for m in block_meta]))
                    continue
                scene_cache = {
                    "box_poses": box_poses,
                    "crate_pose": crate_pose,
                    "settled": settled,
                    "settle_steps": settle_steps,
                    "options": options_by_color,
                    "remaining": sorted(options_by_color, key=lambda c: report["accepted_by_color"].get(c, 0))[:episodes_per_scene],
                    "uses": 0,
                }
            else:
                # Same pile again (for the next colour): put every block back exactly where it came to rest.
                box_poses, crate_pose = scene_cache["box_poses"], scene_cache["crate_pose"]
                settled, settle_steps = scene_cache["settled"], scene_cache["settle_steps"]
                _write_blocks(settled)
                scene.write_data_to_sim()
                for _ in range(6):
                    robot.actuators.target_command.set_position_index(value=q_init_t)
                    scene.write_data_to_sim()
                    sim.step(render=False)
                    _update_assets()

            # Colour for this episode: of the colours this pile allows, the one with the fewest episodes so far.
            target_color = min(
                scene_cache["remaining"], key=lambda c: (report["accepted_by_color"].get(c, 0), args_cli.colors.index(c))
            )
            scene_cache["remaining"].remove(target_color)

            plan_result = None
            target_idx = -1
            pinch_used = "width"
            shift_used = 0.0
            n_checked = 0
            for opt in scene_cache["options"][target_color]:
                n_checked += 1
                pose_adj = settled[opt["block"]].copy()
                pose_adj[:2] = opt["xy"]
                gyaw = opt["yaw"] + float(rng.uniform(-1, 1)) * float(gcfg.get("yaw_jitter_rad", 0.03))
                res = _plan_pick_and_lift(q_init, offset, pose_adj, block_meta[opt["block"]], layout, gyaw, opt["pinch"])
                if res is None:
                    _bump(report["candidate_skipped"], f"[{opt['pinch']}] no IK solution / out of reach")
                    continue
                plan_result, target_idx, pinch_used, shift_used = res, opt["block"], opt["pinch"], opt["shift_m"]
                break

            if plan_result is None:
                _bump(report["scene_resampled"], f"no reachable {target_color} grasp")
                continue

            traj, ik_err = plan_result
            _log(f"attempt {attempts}: target {block_meta[target_idx]['name']} after {n_checked} candidate(s), {len(traj)} frames")
            t_ep0 = time.time()
            ep_dir = out_root / f"ep_{generated:04d}"
            ov_dir = ep_dir / "cam_overhead"
            wr_dir = ep_dir / "cam_wrist"
            ov_dir.mkdir(parents=True, exist_ok=True)
            wr_dir.mkdir(parents=True, exist_ok=True)

            states_j: list[np.ndarray] = []
            states_g: list[float] = []
            rel_T_blk: np.ndarray | None = None
            offset_in_hand: np.ndarray | None = None
            track_err = 0.0
            grip_engage = max(0.35, max(g for _, g in traj) * 0.85)
            hand_tol = np.asarray(qc_cfg.get("max_block_offset_in_hand_m", [0.012, 0.012, 0.015]), dtype=np.float64)
            engage_failed = False
            z_block_start = float(settled[target_idx, 2])

            prof = {"step": 0.0, "cam": 0.0, "write": 0.0}
            for frame_idx, (q_cmd, g_cmd) in enumerate(traj):
                t_a = time.time()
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
                            offset_in_hand = rel_T_blk[:3, 3].copy()
                            # (3) The block is only held if it really is between the closing fingers.
                            if np.any(np.abs(offset_in_hand) > hand_tol):
                                engage_failed = True
                                break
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
                    if is_render:
                        scene.update(sim_dt)
                    else:
                        _update_assets()
                if engage_failed:
                    break
                prof["step"] += time.time() - t_a
                t_a = time.time()

                # Sample state + dual RGB cameras at 15 Hz
                q_meas = robot.data.joint_pos.torch[0].detach().cpu().numpy().astype(np.float32)
                track_err = max(track_err, float(np.max(np.abs(q_meas - q_cmd))))
                states_j.append(q_meas)
                states_g.append(float(g_cmd))

                rgb_ov = _extract_rgb(cam_overhead)
                rgb_wr = _apply_wrist_distortion(_extract_rgb(cam_wrist), wrist_map)
                prof["cam"] += time.time() - t_a
                t_a = time.time()
                cv2.imwrite(str(ov_dir / f"{frame_idx:06d}.jpg"), cv2.cvtColor(rgb_ov, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(wr_dir / f"{frame_idx:06d}.jpg"), cv2.cvtColor(rgb_wr, cv2.COLOR_RGB2BGR))
                prof["write"] += time.time() - t_a

                if args_cli.save_debug_frames and frame_idx in (0, len(traj) - 1):
                    print(
                        f"  ep_{generated:04d} f{frame_idx:03d}: ov_mean={rgb_ov.mean():.1f} wr_mean={rgb_wr.mean():.1f}"
                    )

            _log(f"attempt {attempts}: {len(states_j)} frames recorded in {time.time() - t_ep0:.1f}s  (physics+render {prof['step']:.1f}s, camera readback {prof['cam']:.1f}s, jpeg writes {prof['write']:.1f}s)")
            # (5) Automatic quality check on what physics actually did
            final = _read_blocks()
            others = [i for i in range(len(block_meta)) if i != target_idx]
            bystander = float(np.max(np.linalg.norm(final[others, :3] - settled[others, :3], axis=1)))
            joints_arr = np.stack(states_j, axis=0).astype(np.float32) if states_j else np.zeros((0, 6), np.float32)
            grip_arr = np.asarray(states_g, dtype=np.float32)
            qc = sl.episode_qc(
                qc_cfg,
                target_color=target_color,
                lifted_color=block_meta[target_idx]["color"],
                lift_dz=float(final[target_idx, 2]) - z_block_start,
                block_end_z=float(final[target_idx, 2]),
                bystander_max_move=bystander,
                joint_track_err=track_err,
                block_in_hand_offset=offset_in_hand,
                n_frames=len(states_j),
                finite=bool(np.isfinite(joints_arr).all() and np.isfinite(grip_arr).all() and np.isfinite(final).all()),
            )
            if engage_failed:
                qc["ok"] = False
                qc["failures"].append("fingers did not close around the block")

            task_str = f"pick a {target_color} terminal block and lift it"
            timestamps = (np.arange(len(states_j), dtype=np.float32) / float(fps)).astype(np.float32)
            meta_dict = {
                "task": task_str,
                "fps": fps,
                "source": "isaac_sim",
                "target_color": target_color,
                "target_block": block_meta[target_idx]["name"],
                "target_variant": block_meta[target_idx]["variant"],
                "target_defect": block_meta[target_idx]["defect"],
                "target_rule": "nearest_feasible_to_start",
                "grasp_pinch": pinch_used,
                "grasp_shift_m": round(shift_used, 4),
                "candidates_checked": n_checked,
                "scene_reuse_index": scene_cache["uses"],
                "visual_dr": "clean" if is_clean else "randomized",
                "ik_max_err_m": round(ik_err, 5),
                "box_poses": {k: [round(v[0], 4), round(v[1], 4), round(math.degrees(v[2]), 2)] for k, v in box_poses.items()},
                "pile_settle_steps": settle_steps,
                "qc": qc,
            }

            scene_cache["uses"] += 1
            if not qc["ok"]:
                scene_cache = None
                for why in qc["failures"]:
                    _bump(report["qc_failed"], why)
                print(f"[REJECT] attempt {attempts}: {'; '.join(qc['failures'])}")
                if args_cli.keep_rejected:
                    rej = rejected_dir / f"att_{attempts:05d}"
                    rej.parent.mkdir(parents=True, exist_ok=True)
                    if rej.exists():
                        shutil.rmtree(rej)
                    shutil.move(str(ep_dir), str(rej))
                    (rej / "meta.json").write_text(json.dumps(meta_dict, indent=2) + "\n")
                else:
                    shutil.rmtree(ep_dir, ignore_errors=True)
                continue

            np.savez(ep_dir / "steps.npz", joints=joints_arr, gripper=grip_arr, timestamps=timestamps)
            (ep_dir / "meta.json").write_text(json.dumps(meta_dict, indent=2) + "\n")
            print(
                f"[OK] ep_{generated:04d}: {len(states_j)} frames @ {fps} Hz | {task_str!r} "
                f"(variant={block_meta[target_idx]['variant']}, visual_dr={'clean' if is_clean else 'randomized'}, "
                f"lift={qc['metrics']['lift_dz_m'] * 1000:.0f} mm, bystander={bystander * 1000:.1f} mm, "
                f"ik_err={ik_err * 1000:.2f} mm)"
            )
            generated += 1
            report["accepted"] = generated
            report["accepted_by_color"][target_color] = report["accepted_by_color"].get(target_color, 0) + 1

        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "generation_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"[REPORT] {json.dumps(report)}")

    if generated < args_cli.num_episodes:
        print(f"[ERROR] Only generated {generated}/{args_cli.num_episodes} episodes.", file=sys.stderr)
        return 1

    print(f"Done: generated {generated} episode(s) in {out_root}")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
