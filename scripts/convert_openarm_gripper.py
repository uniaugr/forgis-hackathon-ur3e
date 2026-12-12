#!/usr/bin/env python3
"""Convert the OpenArm "parallel_link" gripper CAD into USD parts for the Isaac Sim twin.

The gripper on UR3_1 is Enactic's OpenArm parallel-link gripper (a Damiao motor, a hand with two linear rails and
two prismatic fingers). Its CAD is open source (Apache-2.0): https://github.com/enactic/openarm_description,
`assets/end_effector/parallel_link`. We do not vendor it: fetch it with `scripts/fetch_openarm_gripper.sh`.

Output (in --out), every part in the HAND frame (z = the approach axis, y = the fingers' opening axis, x = third),
metres, one UsdGeom.Mesh per CAD sub-part with its own UsdPreviewSurface:
    openarm_motor.usd         the motor housing and its silver output ring (the OpenArm link7 bracket above the
                              motor is dropped: on our cell an adapter plate joins the motor to the UR3 flange)
    openarm_hand.usd          the hand: rails, plate, linkage
    openarm_finger_left.usd   a finger, CLOSED, on the +y side  (slide it along +y to open)
    openarm_finger_right.usd  a finger, CLOSED, on the -y side  (slide it along -y to open)
    openarm_gripper.json      the numbers the sim needs (finger tip, stroke, motor top face, masses)

    uv run --with trimesh --with numpy --with pycollada --with usd-core --with networkx --with scipy python scripts/convert_openarm_gripper.py \\
        --openarm-dir ~/openarm_description --out /workspace/assets/openarm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

# OpenArm's parallel_link component (config/link/visuals.yaml, config/joint/*.yaml), metres / radians
VIS = {  # visual origin of each link's mesh (the meshes are in the CAD assembly frame, in mm: scale 0.001)
    "link7": ((-0.5585, 0.0, 0.0), (0.0, np.pi / 2, 0.0)),
    "hand": ((0.0, 0.0, -0.6586), (0.0, 0.0, 0.0)),
    "finger_left": ((0.0, -0.05, -0.673001), (0.0, 0.0, 0.0)),
    "finger_right": ((0.0, 0.05, -0.673001), (0.0, 0.0, np.pi)),
}
HAND_IN_LINK7 = ((0.1001, 0.0, 0.0), (0.0, np.pi / 2, 0.0))  # joint1 (fixed): link7 -> hand
FINGER_JOINT_ORIGIN = {"finger_left": (0.0, 0.005, 0.015), "finger_right": (0.0, -0.005, 0.015)}  # hand -> finger
STROKE_M = 0.044  # URDF limit of each finger (the cell's gripper reports up to 94.6 mm between the fingers)
MOTOR_MIN_CAD_Z_MM = 607.0  # CAD z of the motor housing's top face: everything above it is the link7 bracket
MASSES_KG = {"link7": 0.4055, "hand": 0.1723, "finger": 0.0744}  # from the URDF inertials (link7 incl. its bracket)


def _R(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _T(xyz, rpy=(0.0, 0.0, 0.0)) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = _R(*rpy)
    M[:3, 3] = xyz
    return M


def _material(stage, path: str, rgb255, finish: str):
    """UsdPreviewSurface; the CAD's colour (sRGB) goes in as linear albedo; `finish` picks metal / roughness."""
    lin = (np.array(rgb255[:3], dtype=float) / 255.0) ** 2.2
    metallic, rough = {
        "black_plastic": (0.05, 0.42),
        "dark_metal": (0.85, 0.34),
        "silver": (0.92, 0.22),
    }[finish]
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(v) for v in lin]))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _finish(rgb255) -> str:
    v = int(np.mean(rgb255[:3]))
    return "black_plastic" if v < 60 else ("dark_metal" if v < 140 else "silver")


def _author(out: Path, name: str, geoms: dict[str, trimesh.Trimesh], link_T: np.ndarray, extra_T: np.ndarray) -> dict:
    """One USD file: every CAD sub-part as a mesh, mm -> m, placed by link_T then extra_T (both 4x4, metres)."""
    stage = Usd.Stage.CreateNew(str(out / f"{name}.usd"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, f"/{name}")
    stage.SetDefaultPrim(root.GetPrim())
    bounds_lo, bounds_hi = np.full(3, np.inf), np.full(3, -np.inf)
    mats: dict[str, UsdShade.Material] = {}
    for i, (gname, g) in enumerate(geoms.items()):
        m = g.copy()
        m.apply_scale(0.001)
        m.apply_transform(extra_T @ link_T)
        rgb = getattr(getattr(g.visual, "material", None), "main_color", None)
        rgb = [128, 128, 128, 255] if rgb is None else [int(v) for v in rgb]
        key = f"c{rgb[0]}_{rgb[1]}_{rgb[2]}"
        if key not in mats:
            mats[key] = _material(stage, f"/{name}/Looks/{key}", rgb, _finish(rgb))
        sm = m.smooth_shaded if hasattr(m, "smooth_shaded") else m  # split at sharp edges, smooth curved faces
        prim = UsdGeom.Mesh.Define(stage, f"/{name}/part_{i:02d}")
        prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        prim.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
        prim.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in sm.vertices]))
        prim.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(sm.faces)))
        prim.CreateFaceVertexIndicesAttr(Vt.IntArray([int(v) for v in sm.faces.reshape(-1)]))
        nrm = np.asarray(sm.vertex_normals, dtype=float)
        if len(nrm) == len(sm.vertices):
            prim.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, n)) for n in nrm]))
            prim.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(mats[key])
        bounds_lo = np.minimum(bounds_lo, m.bounds[0])
        bounds_hi = np.maximum(bounds_hi, m.bounds[1])
    stage.GetRootLayer().Save()
    return {"parts": len(geoms), "bounds_min_m": bounds_lo.round(5).tolist(), "bounds_max_m": bounds_hi.round(5).tolist()}


def _load(dae: Path) -> dict[str, trimesh.Trimesh]:
    scene = trimesh.load(str(dae), force="scene")
    return {k: v for k, v in scene.geometry.items() if isinstance(v, trimesh.Trimesh)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--openarm-dir", required=True, type=Path, help="a clone of enactic/openarm_description")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    meshes = args.openarm_dir / "assets" / "end_effector" / "parallel_link" / "meshes" / "visual"
    args.out.mkdir(parents=True, exist_ok=True)

    hand_in_l7 = _T(*HAND_IN_LINK7)
    to_hand = np.linalg.inv(hand_in_l7)  # link7 frame -> hand frame
    info: dict = {}

    link7 = _load(meshes / "link7.dae")
    motor = {k: g for k, g in link7.items() if g.bounds[0][2] >= MOTOR_MIN_CAD_Z_MM}
    info["motor"] = _author(args.out, "openarm_motor", motor, _T(*VIS["link7"]), to_hand)

    info["hand"] = _author(args.out, "openarm_hand", _load(meshes / "hand.dae"), _T(*VIS["hand"]), np.eye(4))

    finger = _load(meshes / "finger.dae")
    for side in ("left", "right"):
        key = f"finger_{side}"
        info[key] = _author(
            args.out, f"openarm_{key}", finger, _T(*VIS[key]), _T(FINGER_JOINT_ORIGIN[key])
        )

    # the numbers the sim needs, all in the hand frame
    tip_z = info["finger_left"]["bounds_max_m"][2]
    motor_top_x = info["motor"]["bounds_min_m"][2]  # the motor's top face (min z in the hand frame: it is behind)
    info.update(
        {
            "frame": "hand: z = approach axis (to the fingertips), y = fingers' opening axis, x = third",
            "finger_tip_z_m": tip_z,
            "motor_top_z_m": motor_top_x,
            "motor_top_to_tip_m": round(tip_z - motor_top_x, 5),
            "finger_closed_inner_y_m": info["finger_left"]["bounds_min_m"][1],
            "finger_stroke_urdf_m": STROKE_M,
            "hand_width_y_m": info["hand"]["bounds_max_m"][1] - info["hand"]["bounds_min_m"][1],
            "masses_kg": MASSES_KG,
            "mass_total_kg": round(MASSES_KG["link7"] + MASSES_KG["hand"] + 2 * MASSES_KG["finger"], 4),
            "source": "https://github.com/enactic/openarm_description (Apache-2.0), assets/end_effector/parallel_link",
        }
    )
    (args.out / "openarm_gripper.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({k: v for k, v in info.items() if k not in ("masses_kg",)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
