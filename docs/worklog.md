# Worklog (newest first)

One entry per piece of work: who, what, what we found, what's next. Keep it short.

## 2026-12-12: Sim-to-real visual alignment (distortion, HDRI glare, textures, clutter) (Joseph)
- Upgraded `scripts/convert_cad_blocks.py` housings to lower-roughness polyamide with clearcoat (`0.25`) and sharper metallic shaders on clamps/screws/busbars.
- Added radial barrel distortion (`cv2.remap`, `barrel_k1=0.26 ± 0.05` at `7.9 mm` wide FoV) on `cam_wrist` in `config/sim_layout.json` and `scripts/sim_ur3_kitting.py` to match real `cam1` optics.
- Added studio HDRI dome (`photo_studio_01_4k.hdr`) + 2 jittered overhead `RectLight` panels, procedural scuffed-acrylic & polypropylene crate textures (`/workspace/assets/textures/`), block/bin roughness & albedo DR, persistent black cables, ChArUco/Forgis cards, and randomized peripheral clutter props.
- Re-verified `--pose-check` and ran 3-episode smoke test (`ik_err` `0.31-0.46 mm`), validated `datasets/sim_smoke_v3` (`216 frames`, `3 tasks`, `0 warning(s)`).

## 2026-12-12: Stage 3 Qwen3.8-27B defect & color inspection service (Joseph)
- Built `scripts/defect_inspector_server.py` (stdlib HTTP wrapper around `llama-server` with strict JSON schema,
  automatic reference-image lookup from `refs/`, and `kit`/`reject`/`return_to_source` routing),
  `scripts/defect_inspector_client.py` (supports saved files, raw bytes, and `--live` `cell_api` capture with
  auto-downscaling), `scripts/setup_pf_inspector.sh`, `docs/defect-inspection.md`, and offline tests in
  `tests/test_defect_inspector.py`.

## 2026-12-12: Calibrated cell twin & CAD block USDs in Isaac Sim (Joseph)
- Calibrated `cam2` (`[0.529, -0.279, 0.765]` -> `[0.319, -0.252, 0.0]`, 4:3 `640x480` dataset crop & `640x640` full sensor) and `cam1` (`640x360` 16:9 on `+X_flange` L-bracket) directly against live `UR3_1` `state()` + `cam1`/`cam2` images.
- Added `scripts/convert_cad_blocks.py` to convert the official `RS PRO 878-7496` (blue/black) and `Wieland WTN 4` (beige) binary STLs (kept outside git in Brev `/workspace/assets/`) into 6 multi-material USD rigid bodies (`convexHull` colliders + linear PBR housings/clamps/screws/busbars, including `missing_screw` defect variants).
- Updated `config/sim_layout.json` and `scripts/sim_ur3_kitting.py` with realistic Euro source crate, green kit / blue reject bins, white worktop, Jetson, camera mast, articulated tapered Damiao gripper fingers along `+-Y_flange`, and `--pose-check` / `--cam2-full-sensor`.
- Verified `--pose-check` side-by-side with live `cam1`/`cam2`, ran a 3-episode CAD smoke test (`ik_err` `0.46-0.50 mm`), and validated `datasets/sim_smoke_v2` (`216 frames`, `3 tasks`, `0 warning(s)`).

## 2026-12-12: Isaac Sim UR3 kitting data generator on Brev (Joseph)
- Set up and verified the pipeline inside Brev container `vscode` (`isaac-launchable-b3636b`, L40S, Isaac Sim 6.2 / Isaac Lab 3.0).
- Verified `ur3.usd` with `rot=(0,0,1,0)` (XYZW) aligns `wrist_3_link` with `ur_kinematics.flange(q)` to 0.000 mm.
- Added `config/sim_layout.json` and `scripts/sim_ur3_kitting.py` (UR3, animated gripper, 3 bins, 20 blocks, `cam_overhead` & `cam_wrist`).
- Ran 3-episode smoke test (blue/black/beige pick-and-lift), exported to `datasets/sim_smoke` (`216 frames`, `3 tasks`), and passed `lerobot_export.py validate` with `0 warning(s)`. Verified camera renders visually.
- Next: update `config/sim_layout.json` with exact measured cell coordinates, batch-generate sim rollouts + Cosmos Transfer, and record real `cell_api` demos to co-train GR00T N1.7.

## 2026-12-12: shared LeRobot v2.1 + GR00T N1.7 data pipeline (Joseph)
- Diagnosed the low-z stop in freedrive via `watch_state.py`: stays in `freedrive` at `z=+0.048 m`, trips UR safety
  violation (`mode=error`) by `z=+0.015 m` (joints away from limits). Needs organiser pendant adjustment or crate riser.
- Added `scripts/lerobot_export.py` (`LeRobotV2Writer`, `convert-real`, `convert-npz`, `merge`, `validate`),
  `config/gr00t_ur3_modality.py`, `scripts/train_gr00t_n17.sh`, `docs/data-pipeline.md`, and offline tests in
  `tests/test_lerobot_export.py` (all passing).
- Added `pyarrow`, `av`, `mcap`, and `mcap-ros2-support` to `pyproject.toml` / `uv.lock`.
- Next: connect Isaac Sim rollouts on Brev (and real `cell_api` picks once workspace/z-limit is settled) to the shared
  LeRobot v2.1 dataset and run the first GR00T N1.7 fine-tune.

## 2026-12-12: OpenArm gripper and wrist lens in the sim (Joseph)
- The real gripper is Enactic's OpenArm parallel-link gripper (Apache-2.0 CAD). `scripts/convert_openarm_gripper.py`
  makes USD parts from it; `sim_ur3_kitting.py` builds it (adapter plate + motor + hand + two sliding fingers). See
  [gripper.md](gripper.md). The CAD's motor-top-to-fingertip length (151 mm) vs `tool.yaml`'s 176 mm TCP implies a
  ~25 mm adapter plate: to be measured on the real arm. CAD mass 0.73 kg vs `tool.yaml`'s unweighed 0.6 kg.
- Sim `cam_wrist` now uses a Brown-Conrady distortion fitted to the real `cam1`; `--clean-fraction` mixes episodes with
  nominal lighting/materials with randomized ones.
- Sim data generation runs at ~10 s per 73-frame episode on the shared Brev L40S.
- Known gaps before scaling up data (see the next entry once done): the three boxes' pose is not randomized, the 20
  blocks are scattered flat (no real jumble), the grasp is a kinematic attach with no collision check on the fingers,
  and nothing checks the lift automatically.

## 2026-12-12: keyboard teleop prepared (Joseph)
- Added `scripts/keyboard_teleop.py` (Cartesian keyboard control through the cell's servo, plus recording keys),
  `scripts/ur_kinematics.py` and `scripts/check_kinematics.py`. See [teleop.md](teleop.md).
- The cell has no keyboard input, so IK runs on the laptop. `servo_pose` is listed in the cell's commands but is not in
  cell_api 0.4.0's Python client, so we send joint targets through `servo`.
- Verified read-only: our UR3 DH model matches the robot (fitted tool offset = 17.7 cm along the tool z, 0.5 deg).
  Offline tests pass. Dry run against the real arm state works (nothing sent).
- NOT yet run on the moving arm. Needs: workspace box measured (the script refuses to move without it) and someone
  at the emergency stop.

## 2026-12-12: first connection to the cell (Joseph)
- Cell gateway is `192.168.252.40:5560` on the event Wi-Fi. Reachable from a laptop on `192.168.252.x`.
- `check_cell.py`: all `ok` (UR3, mode `ready`, gripper, cam1 1280x720, cam2 2840x2840, recording).
- `first_steps.py`: passed with someone at the emergency stop. Wrist moved +5 deg and back; gripper 94.6 mm open,
  0.7 mm closed; cam1 image saved.
- Found: cam2 overexposed/blurry; no workspace box on the gateway; no teleop controller on the Jetson.
- Added: this repo's structure (README, CLAUDE.md, docs/, scripts/measure_workspace.py, config/).
- Next: measure the workspace box (`scripts/measure_workspace.py`) and hand `config/workspace.yaml` to the organisers;
  fix cam2 focus/exposure; decide how we record demonstrations (controller vs freedrive).
