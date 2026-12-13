# Worklog (newest first)

One entry per piece of work: who, what, what we found, what's next. Keep it short.

## 2026-12-13 — Integrate `droid_mix_3k` DROID VLA picker with Vision-IK fallback (joseph/pipeline-shell)
- Vendored `scripts/droid_adapter.py` and `scripts/droid_frame_const.py` verbatim from `cell/droid_grasp/` and added `DroidGrootPicker` + `build_droid_obs()` in `scripts/kitting_pipeline.py` (`--vla-mode droid`, now default on `127.0.0.1:5577`; `--vla-mode native` keeps `new_embodiment` joint-space support).
- Preserved `FallbackPicker` → `VisionIKPicker` as the default (`--picker auto`) so misses, IK failures, or server outages cleanly recover to hover and fall back to Vision-IK while fatal `SafetyError`/`CellError`/`RunInterrupted` still propagate.
- Updated `scripts/run_groot_tunnel.sh` defaults to `groot-h100x2:5577` and wired live read-only DROID probing into `--check-only`.
- Verified: 136 offline tests pass; live read-only `--check-only` against `UR3_1` + `groot-h100x2:5577` succeeded (`fk_err=3.38 mm`, `obs=0.83 s`, `policy=1.32 s`, `eef_shape=[1, 40, 9]`, `dp_step0=1.5 mm`), leaving only the Jetson `j5` gateway limit as a blocker.

## 2026-12-13 — Calibrated `cam2` hand-eye homography + distortion & multi-plane ray intersection (joseph/pipeline-shell)
- Saved teammate's ChArUco hand-eye calibration (`0.27 px` train RMS, `1.7–4.2 mm` val) to `config/cam2_calibration.json` and generated `config/overhead_homography.json` via `PixelToTable.from_camera_calibration()`.
- Upgraded `PixelToTable` in `scripts/scene_perception.py` to support OpenCV undistortion (`cv2.undistortPoints` / `cv2.projectPoints`), exact per-height ray-plane intersection (`z=0.030 m` pieces, `0.069 m` crate, `0.095 m` kit/reject bins, `0.0 m` workspace mask), and automatic `2240×1680` vs `2840×2840` framing while staying drop-in compatible with plain `H`.
- Verified live TCP `[0.3625, -0.2671, 0.1651]` projects cleanly onto the midpoint between the open gripper jaws in `before_cam2.jpg`, and `0.0000 mm` round-trip error across all `z` planes and both resolutions.

## 2026-12-13 — Startup global bin detection, wrist-cam piece counting & full pipeline evaluation (joseph/pipeline-shell)
- Added `detect_bins_global()`, `count_pieces_wrist()`, `WristCameraScene`, and `PixelToTable.from_cam_overhead()` (auto-matching `2840x2840` vs `2240x1680` `cam2` aspect ratio) in `scripts/scene_perception.py`.
- Wired `--detect-bins`, `--observe-camera cam1|cam2`, and `--homography-from-layout` into `scripts/kitting_pipeline.py` and `run_check_only()`. At startup, `--detect-bins` parks aside once, masks `cam2` to `workspace_box` (filtering off-table clutter like chairs), locates all three bins, preflights them, and locks them into `stations`.
- Fixed a masking bug caught on captured `before_cam2.jpg`/`after_cam2.jpg`: only exclude the grey crate hull when `crate_ok` is true so an arm-merged grey blob does not mask out the kit/reject bins.
- Evaluation: 132 offline tests pass; `--sim` completes the 5-piece kit cleanly when workspace box encloses the inspection arc; captured `before_cam1.jpg`/`after_cam1.jpg` count `{blue: 5, beige: 2, black: 4}`; `before_cam2.jpg` finds kit `[0.154, -0.302]` & reject `[0.198, -0.118]` while properly rejecting arm-occluded crate; Atlas self-check passes for all 3 colours; live read-only `--check-only` connected to `UR3_1` + `groot-inference:5558` (first jump 0.72 deg, zero motion) and confirmed remaining physical blockers (unreachable `inspect_xyz`/`inspect_quat` + `z=0.525 > 0.44`, out-of-box `HOME_JOINTS` `x=-0.085 < -0.02`, uncalibrated `overhead_homography.json`, and VLA grasp quality).

## 2026-12-13 — Vision-IK fallback picker and VLA circuit-breaker (joseph/pipeline-shell)
- Added `PieceTarget` and `locate_pieces()` in `scripts/scene_perception.py` so `CameraScene.observe_image()` outputs base-frame `(x, y)` and narrow-axis pinch yaw for every detected piece in the grey box (`Scene.pieces`).
- Added `VisionIKPicker` and `FallbackPicker` in `scripts/kitting_pipeline.py`:
  - `VisionIKPicker` ranks isolated reachable candidates near the crate centre, skips spots that missed earlier, verifies full transit-to-grasp IK and workspace safety before moving, aligns jaws across the block's narrow axis, and runs a slow verified straight-line pick.
  - `FallbackPicker` (`--picker auto`, default, or `--picker groot --fallback vision`) recovers cleanly to hover and delegates to `VisionIKPicker` on VLA grasp failures or inference outages, switching permanently after `--vla-fallback-after` consecutive VLA failures (default 2) while always propagating `SafetyError`, `CellError`, `IKError`, and `RunInterrupted`.
  - `--picker vision` also runs pure Vision-IK directly without requiring a GR00T server.
- Added 5 regression tests (including full-lift reachability filtering and fatal-error propagation); 127 tests pass.

## 2026-12-13 — Align kitting shell with live `groot-inference` VLA and real `UR3_1` cell (joseph/pipeline-shell)
- Verified read-only against live `UR3_1` (`192.168.252.40:5560`), live `groot-inference:5558` (`ur3_strict_2k/checkpoint-2000`), and the `ur3_strict` dataset.
- Fixed camera framing in `scripts/groot_policy_client.py` (`format_camera_frame` / `as_recorded`: `cam2` `2840x2840` -> centred `2240x1680` ROI -> `640x480`; `cam1` `1280x720` -> centred `960x720` -> `640x480`) and parallelised camera grabs (~0.41 s).
- Hardened `GrootPicker` for real-robot timing and `ur3_strict`: lowered gripper close threshold `0.60 -> 0.30` (real blocks close at `0.36..0.79`), raised step budget `160 -> 900` (with 90 s cap), added 2.0 s stationary servo hold tails (capped at 2.9 s) plus a fresh 2.9 s hold before blocking `gripper_close()`, and added mid-pick mode + follow-error checks.
- Added `pyzmq`, `msgpack`, `msgpack-numpy` to `pyproject.toml`/`uv.lock`, updated `FakeCell(real=live)` to inherit real `capabilities()` limits (incl. `±inf` on j6) and fitted tool offset, improved `ur_ik.solve()` / `Arm.preflight()` diagnostics, added `.env` loading, `--check-only`, default `--groot-server 127.0.0.1:5558`, and `scripts/run_groot_tunnel.sh`.
- 121 offline tests pass; live read-only `--check-only` and `groot_policy_client.py` dry run succeeded (obs 0.41 s, policy 0.57–1.05 s, first jump 0.32 deg, no arm motion). Surfaced live blockers: cell in `freedrive`, `inspect_xyz`/`inspect_quat` violates real UR3 `joint_min..joint_max` (6 raw IK solutions, none inside limits) and `workspace_box.json` (`z=0.525 > 0.44`), `HOME_JOINTS` `x=-0.088 < -0.02`, and remaining config/calibration/atlas files.

## 2026-12-13 — Atlas inspection and closed-gripper recovery (Codex, joseph/pipeline-shell)
- Integrated the OpenCV baseline from joseph/defect-baselines at c795a3e. Added two-camera colour matching,
  pair logs, a closed-jaw simulation check and a full oracle-picking video demo. Synthetic screw and foot defects
  were rejected. Real reference captures and contact validation remain outstanding.

## 2026-12-13 — First-miss scrambling and inspection TCP (Codex, joseph/pipeline-shell)
- The simulated scrambler now acts after one missed pick and targets that colour. The pipeline and demos share
  the measured base-frame inspection TCP. Verified the simulated pose during inspection and successful recovery
  on pick two. Live bin geometry, workspace clearance and physical contact remain unverified.

## 2026-12-13 — Targeted scrambling experiment (Codex, joseph/pipeline-shell)
- Added a simulation-only reset hook and eight tests. A 50 mm drag brought a visible beige piece into picking
  range. Ground-truth poses and sticking contact are assumed. No hardware motion or live reset changes.

## 2026-12-13 — Kitting failure handling (Codex, joseph/pipeline-shell)
- Added cancellation during blocking moves, grip and release checks, stricter camera and configuration checks,
  bounded reset and inspection retries, and sampled tool clearance on joint transfers.
- Offline tests cover cell errors, timeouts, malformed actions, lost grasps and failed releases. The simulated
  five-piece kit took seven picks with two defects. Hardware, collision geometry and final bin contents remain unverified.

## 2026-12-12: Pipeline shell + IK path checks + head-camera perception (Joseph, branch `joseph/pipeline-shell`, not pushed)
- `scripts/kitting_pipeline.py`: recipe -> observe -> choose colour (most requested seen, else most visible needed, else NEEDS_RESET) ->
  hover 17 cm above the grey box floor (z 0.182) -> VLA pick -> back to hover (retry on failure) -> head-camera defect check -> drop at the
  detected box centre -> back to hover. `scripts/ur_ik.py` verifies every path before it is sent (the cell's `move_l`/`move_j` do
  the moving). `scripts/scene_perception.py` + `scripts/calibrate_overhead.py`: box centres and piece counts from cam2. `scripts/fake_cell.py`:
  virtual cell for tests / dry runs. See `docs/pipeline.md`.
- Finding: tool-down reach above the source crate tops out at z = 0.20 m; the pre-flight checks the detected centres every cycle.
- Not done: camera calibration, taught stations / inspect pose, reset logic; HSV tuned on one real frame; nothing has moved the real
  arm; GrootPicker is tested with a fake policy only. check position (`inspect_xyz`, always IK) is not decided yet.

## 2026-12-12: Sim data generator made ready for GR00T (box poses, real jumble, grasp check, QC) + training smoke test (Joseph)
Milestone: start above the middle of the grey crate, grip the piece of the asked colour from 20 jumbled pieces
(10 blue / 8 black / 2 beige), lift it. All six gaps from the readiness review are addressed.
- **Box poses vary every scene**: crate / kit bin / reject bin jittered (`randomization` in `config/sim_layout.json`: +-10 mm,
  +-6..8 deg), rejected if two bins come closer than 4 mm. Bins are now one Xform each (`_spawn_bin` / `_set_bin_pose`).
- **Real jumble**: blocks are released on a jittered 4x6 grid, 25 % on an upper layer (beige is 3x as likely to land there, or
  it is almost never graspable), and PhysX settles them. Settled = nothing moved >1 mm / 1.5 deg over 20 steps (raw velocity never
  reaches zero for stacked thin plates; the blocks also got linear/angular damping).
- **Grasp check with the real gripper**: `scripts/sim_scene_logic.py` models the OpenArm hand, motor and a 7-slice finger (measured
  from the CAD) as oriented boxes and checks the descent and the closing sweep against every other block and the crate walls.
  Both pinch directions (across width / across length) and +-15 mm shifts along the pinched edge are tried. The grasp is
  still a rigid attach once closed (no finger-block friction): geometrically valid, not contact physics.
- **One target rule**: nearest feasible block of the asked colour to the start point (`target_rule` in meta.json). The colour of
  an episode comes from what the pile allows, fewest episodes so far first.
- **Quality check on every episode** (`qc` in `config/sim_layout.json`): right colour, lifted >= 100 mm, ends >= 140 mm high,
  block between the fingers, other blocks moved <= 20 mm, arm tracked its command, finite data. Failures are deleted
  (`--keep-rejected` keeps them in `rejected/`). `generation_report.json` tallies why scenes/candidates were dropped.
- **Numbers (Brev L40S)**: 30 / 30 episodes accepted, 0 QC failures (blue 16, black 10, beige 4), about 30 s per episode
  (about 15 min for 30). A new pile is accepted in about 1 of 3 attempts; physics runs at about 45 steps/s and recording at about 5 frames/s,
  which is fast enough for a few hundred episodes in a couple of hours.
- **GR00T N1.7 smoke test works** on `datasets/sim_pilot_k` (30 episodes, 2460 frames, validated): 100 steps in 81 s, checkpoint written.
  Things that had to be fixed: LFS wheel (`git lfs pull`), `nvcc` for DeepSpeed (`cuda-nvcc-12-8`), `/dev/shm` of 64 MB (0 dataloader
  workers), Triton cache dir, running inside GR00T's own uv env (`scripts/train_gr00t_n17.sh`). The HF token for the gated
  `nvidia/Cosmos-Reason2-2B` lives only in `~/.cache/huggingface/token` on the Brev box.
- **Not done / open**: the full fine-tune (diffusion head trained) runs out of GPU memory while two idle Isaac Lab "Ant" demos
  hold ~9 GB: the smoke test froze the diffusion head. Loss stayed flat (about 1.22) after 100 steps, as expected: it says nothing yet about
  whether the policy learns the colour. Next: ~300 episodes, full fine-tune, `open_loop_eval.py`.
- Unit tests: `tests/test_sim_scene_logic.py` (14, no simulator needed).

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
