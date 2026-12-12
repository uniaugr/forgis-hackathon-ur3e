#!/usr/bin/env python3
"""Convert official DIN-rail terminal block CAD STLs into multi-material USD rigid objects.

Reads raw binary STLs (housing, clamps, screws, busbar) exported in mm, transforms them into a
centered right-handed Z-up meter frame, authors a clean single-body USD with:
  - PBR `UsdPreviewSurface` materials on visual sub-meshes (`/Block/visuals/*`, NO CollisionAPI)
  - Lightweight watertight `convexHull` mesh collider (`/Block/collider`, invisible guide purpose)
  - `UsdPhysics.RigidBodyAPI`, `UsdPhysics.MassAPI`, and `UsdPhysics.MaterialAPI`

Generated USD variants + `manifest.json` belong outside the public git repository
(e.g. `/workspace/assets/blocks` on Brev).

Run inside Brev container `vscode` from `/workspace/isaaclab`:
  uv run python /workspace/forgis-hackathon-ur3e/scripts/convert_cad_blocks.py \
      --cad-dir /workspace/assets/cad_raw --out-dir /workspace/assets/blocks
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

DEFAULT_CAD_DIR = Path("/workspace/assets/cad_raw")
DEFAULT_OUT_DIR = Path("/workspace/assets/blocks")

MODEL_SPECS = {
    "rs878": {
        "subdir": "rs878",
        "files": {
            "housing": "DIN_terminal_block_RS_878-7496_housing.stl",
            "clamps": "DIN_terminal_block_RS_878-7496_clamp_x2.stl",
            "screws": "DIN_terminal_block_RS_878-7496_screw_M3_x2.stl",
            "busbar": "DIN_terminal_block_RS_878-7496_busbar.stl",
        },
        "busbar_color": (0.74, 0.70, 0.54),  # tin-brass (linear RGB)
        "mass_kg": 0.009,
    },
    "wtn4": {
        "subdir": "wtn4",
        "files": {
            "housing": "DIN_terminal_block_WTN_4_housing.stl",
            "clamps": "DIN_terminal_block_WTN_4_clamp_x2.stl",
            "screws": "DIN_terminal_block_WTN_4_screw_x2.stl",
            "busbar": "DIN_terminal_block_WTN_4_busbar.stl",
        },
        "busbar_color": (0.66, 0.25, 0.070),  # copper-brass (linear RGB)
        "mass_kg": 0.0085,
    },
}

# Linear-space PBR albedos calibrated to match real cam1/cam2 appearance in sRGB
HOUSING_MATERIALS = {
    "blue": {"diffuse": (0.015, 0.075, 0.26), "roughness": 0.24, "metallic": 0.02},
    "black": {"diffuse": (0.011, 0.012, 0.014), "roughness": 0.26, "metallic": 0.03},
    "beige": {"diffuse": (0.42, 0.36, 0.25), "roughness": 0.30, "metallic": 0.02},
}

VARIANTS = [
    {"id": "rs878_blue", "model": "rs878", "color": "blue", "defect": None},
    {"id": "rs878_blue_missing_screw", "model": "rs878", "color": "blue", "defect": "missing_screw"},
    {"id": "rs878_black", "model": "rs878", "color": "black", "defect": None},
    {"id": "rs878_black_missing_screw", "model": "rs878", "color": "black", "defect": "missing_screw"},
    {"id": "wtn4_beige", "model": "wtn4", "color": "beige", "defect": None},
    {"id": "wtn4_beige_missing_screw", "model": "wtn4", "color": "beige", "defect": "missing_screw"},
]


def _transform_mm_to_m_centered(verts_mm: np.ndarray, center_mm: np.ndarray) -> np.ndarray:
    """Right-handed permutation + mm->m scaling around housing bbox center.

    Raw CAD axes (mm): X=thickness, Y=length, Z=profile height.
    Output USD axes (m): X=length, Y=profile height, Z=thickness (det = +1).
    """
    d = (verts_mm - center_mm[None, :]) * 0.001
    return np.column_stack([d[:, 1], d[:, 2], d[:, 0]]).astype(np.float64)


def _create_pbr_material(
    stage: Usd.Stage,
    mat_path: str,
    diffuse: tuple[float, float, float],
    roughness: float,
    metallic: float,
    clearcoat: float = 0.0,
    clearcoat_roughness: float = 0.2,
) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(float(diffuse[0]), float(diffuse[1]), float(diffuse[2]))
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.55, 0.55, 0.55))
    if clearcoat > 0.0:
        shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
        shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(float(clearcoat_roughness))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _author_mesh(
    stage: Usd.Stage,
    prim_path: str,
    verts: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray | None = None,
) -> UsdGeom.Mesh:
    mesh_prim = UsdGeom.Mesh.Define(stage, prim_path)
    mesh_prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh_prim.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)

    points = [Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in verts]
    mesh_prim.CreatePointsAttr(Vt.Vec3fArray(points))
    mesh_prim.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh_prim.CreateFaceVertexIndicesAttr(Vt.IntArray(faces.reshape(-1).astype(np.int32).tolist()))

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    mesh_prim.CreateExtentAttr(
        Vt.Vec3fArray([Gf.Vec3f(float(bmin[0]), float(bmin[1]), float(bmin[2])), Gf.Vec3f(float(bmax[0]), float(bmax[1]), float(bmax[2]))])
    )

    if face_normals is not None:
        normals = [Gf.Vec3f(float(n[0]), float(n[1]), float(n[2])) for n in face_normals]
        mesh_prim.CreateNormalsAttr(Vt.Vec3fArray(normals))
        mesh_prim.SetNormalsInterpolation(UsdGeom.Tokens.uniform)

    return mesh_prim


def _load_stl(path: Path) -> trimesh.Trimesh:
    if not path.is_file():
        raise FileNotFoundError(f"Missing STL file: {path}")
    mesh = trimesh.load(str(path), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Expected Trimesh from {path}, got {type(mesh)}")
    return mesh


def build_variant_usd(cad_dir: Path, out_dir: Path, variant: dict) -> dict:
    vid = variant["id"]
    model_name = variant["model"]
    color_name = variant["color"]
    defect = variant["defect"]

    mspec = MODEL_SPECS[model_name]
    hspec = HOUSING_MATERIALS[color_name]
    model_dir = cad_dir / mspec["subdir"]

    meshes = {part: _load_stl(model_dir / fname) for part, fname in mspec["files"].items()}

    housing_raw = meshes["housing"]
    center_mm = 0.5 * (housing_raw.vertices.min(axis=0) + housing_raw.vertices.max(axis=0))

    transformed: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for part, m in meshes.items():
        if defect == "missing_screw" and part == "screws":
            continue
        verts_m = _transform_mm_to_m_centered(np.asarray(m.vertices), center_mm)
        faces = np.asarray(m.faces, dtype=np.int32)
        tm = trimesh.Trimesh(vertices=verts_m, faces=faces, process=False)
        transformed[part] = (verts_m, faces, np.asarray(tm.face_normals, dtype=np.float64))

    housing_verts = transformed["housing"][0]
    h_min = housing_verts.min(axis=0)
    h_max = housing_verts.max(axis=0)
    size_m = (h_max - h_min).tolist()

    # Convex hull collider computed from processed housing mesh for fast rock-solid PhysX contacts
    hull_src = trimesh.Trimesh(
        vertices=housing_verts, faces=transformed["housing"][1], process=True
    )
    hull = hull_src.convex_hull

    usd_path = out_dir / f"{vid}.usd"
    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    root = UsdGeom.Xform.Define(stage, "/Block")
    stage.SetDefaultPrim(root.GetPrim())

    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass_api = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass_api.CreateMassAttr(float(mspec["mass_kg"]))

    UsdGeom.Scope.Define(stage, "/Block/looks")
    materials = {
        "housing": _create_pbr_material(
            stage,
            "/Block/looks/housing_mat",
            hspec["diffuse"],
            hspec["roughness"],
            hspec["metallic"],
            clearcoat=0.25,
            clearcoat_roughness=0.18,
        ),
        "clamps": _create_pbr_material(stage, "/Block/looks/clamp_mat", (0.86, 0.87, 0.89), 0.14, 0.95),
        "screws": _create_pbr_material(stage, "/Block/looks/screw_mat", (0.78, 0.80, 0.84), 0.16, 0.95),
        "busbar": _create_pbr_material(stage, "/Block/looks/busbar_mat", mspec["busbar_color"], 0.14, 0.96),
    }

    phys_mat = UsdShade.Material.Define(stage, "/Block/looks/physics_mat")
    phys_api = UsdPhysics.MaterialAPI.Apply(phys_mat.GetPrim())
    phys_api.CreateStaticFrictionAttr(0.70)
    phys_api.CreateDynamicFrictionAttr(0.60)
    phys_api.CreateRestitutionAttr(0.05)

    UsdGeom.Scope.Define(stage, "/Block/visuals")
    for part, (verts_m, faces, fnorms) in transformed.items():
        vis_mesh = _author_mesh(stage, f"/Block/visuals/{part}", verts_m, faces, fnorms)
        binding = UsdShade.MaterialBindingAPI.Apply(vis_mesh.GetPrim())
        binding.Bind(materials[part])

    collider_mesh = _author_mesh(
        stage,
        "/Block/collider",
        np.asarray(hull.vertices, dtype=np.float64),
        np.asarray(hull.faces, dtype=np.int32),
        np.asarray(hull.face_normals, dtype=np.float64),
    )
    img_api = UsdGeom.Imageable(collider_mesh.GetPrim())
    img_api.MakeInvisible()
    img_api.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(collider_mesh.GetPrim())
    mesh_col = UsdPhysics.MeshCollisionAPI.Apply(collider_mesh.GetPrim())
    mesh_col.CreateApproximationAttr().Set("convexHull")
    col_bind = UsdShade.MaterialBindingAPI.Apply(collider_mesh.GetPrim())
    col_bind.Bind(phys_mat, materialPurpose="physics")

    stage.GetRootLayer().Save()

    return {
        "id": vid,
        "usd": usd_path.name,
        "model": model_name,
        "color": color_name,
        "defect": defect,
        "mass_kg": float(mspec["mass_kg"]),
        "size_m": [round(float(x), 6) for x in size_m],
        "hull_faces": int(len(hull.faces)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert DIN-rail terminal block CAD STLs to USD assets.")
    parser.add_argument("--cad-dir", type=Path, default=DEFAULT_CAD_DIR, help="Directory with rs878/ and wtn4/ STLs.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for .usd files.")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}
    for variant in VARIANTS:
        entry = build_variant_usd(args.cad_dir, args.out_dir, variant)
        manifest[entry["id"]] = entry
        dims_mm = [round(x * 1000.0, 2) for x in entry["size_m"]]
        print(
            f"[OK] {entry['usd']:32s} size={dims_mm} mm hull_faces={entry['hull_faces']} defect={entry['defect']}"
        )

    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {manifest_path} ({len(manifest)} variants)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
