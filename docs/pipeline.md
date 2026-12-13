# Kitting pipeline shell and IK

`scripts/kitting_pipeline.py` is the outer loop: colour recipe -> observe -> choose -> pick -> check -> place, until the kit is right.
Built on the teammates' `scripts/motion_primitives.py` (taught home, `move_j`), the GR00T client and the two-view OpenCV atlas.

```
"3 blue, 1 black, 1 beige"
 loop until kit complete / 10 min / stop / 3 failed picks in a row:
   OBSERVE  arm at the observe pose (default: taught home, out of the head camera's view)
            head camera: centres of the grey (source), kit and reject boxes + pieces per colour in the grey box
   CHOOSE   1. the colour requested the most that is seen in the box (ties: the more visible one)
            2. else the NEEDED colour seen the most
            3. else NEEDS_RESET (hook, not written: the run stops with a clear reason)
   HOVER    IK to the grey box centre, 17 cm above its floor (tool z 0.182 m, tool down)
   PICK     the VLA grasps that colour; then ALWAYS back to the hover pose
            failed -> open, reobserve, attempt targeted SCRAMBLE if enabled, reobserve after a drag
   CHECK    held piece to the fixed check position (IK with configured TCP quaternion) -> atlas: colour + defect -> kit | reject | return_to_source
   PLACE    centre of the destination box (as detected), drop, back to the hover pose above the grey box
```
The tally uses the inspected colour. The shell checks grip at pickup, before and after inspection, and at the drop.
It records a placement only after the gripper reports empty, before retreat. This does not prove the piece landed
inside the bin. Drops still target the centre, so accumulation and the final contents need physical verification.

## Failure handling
- A stop request or deadline triggers a watchdog that calls the arm and gripper stops even during a blocking move.
  Ctrl-C, cell errors, planning failures and inconsistent grip feedback also stop the run. An unanswered stop is
  reported in the result. Pending network requests can still take until their own timeout to return.
- No automatic recovery, opening or homing follows a fault. A piece may still be held. Check the cell before restarting.
- Invalid GR00T batches are refused. The first close command ends the batch and the policy must demonstrate a lift.
  The gripper closes during the servo session. Verify gateway timing with the real policy before relying on this.
- An unavailable inspector or an uncertain non-defective reading gets one fresh inspection. Persistent service
  failure stops the run holding the piece. A known defect or persistent confidence below 0.70 goes to reject.
- A configured scrambler gets the first miss after a fresh reliable observation. Only the missed colour is eligible.
  Successful scrambles and general resets share a two-action budget. When scrambling is unavailable or declined,
  the normal fallback remains three consecutive misses or no requested colour visible, then `needs_reset` by default.

## IK: what it is for (and not for)
The cell has `move_l` / `move_j` and the policy outputs joint targets, so **IK does not move the arm**. `scripts/ur_ik.py`
(closed form, 8 branches, nearest-solution choice, straight-line planner) **verifies every path before the command is sent**,
because the gateway enforces no workspace box: reachability, workspace box, tool above the table, joint limits, no elbow/wrist
flip along a line. Sampled joint transfers must also keep the tool above the highest rim plus release clearance.
These checks do not model arm links, the carried piece, the mast or other equipment. The solver also lets the pipeline run offline (`--sim`, tests) and as a dry run.
Reach (sim-twin layout, tool down): at most z = 0.20 m above the source crate, so the carry height is 0.19 m. The pre-flight
re-checks reachability for the *detected* box centres every cycle and refuses what does not fit.

## Perception (`scripts/scene_perception.py`)
Classical colour segmentation, no model. Two modes are supported:
- **Calibration**: `config/cam2_calibration.json` (ChArUco hand-eye, `2240×1680`, `0.27 px` train RMS, `1.7–4.2 mm` val error) is compiled into `config/overhead_homography.json` (`PixelToTable.from_camera_calibration()`). `PixelToTable.load()` uses the full camera matrix, OpenCV distortion, and `base_from_camera` extrinsics to undistort pixels and intersect rays at each object's true height (`z = 0.030 m` pieces, `0.069 m` crate mid-height, `0.095 m` kit/reject bin rims, `0.0 m` workspace mask) while auto-handling both `2240×1680` and `2840×2840` frames. `H` (at `z = 0.030 m`) and `H_by_plane` are also saved for plain-homography callers. `scripts/calibrate_overhead.py` and `--homography-from-layout` remain available as fallbacks.
- **Startup global bin detection (`--detect-bins`)**: parks the arm out of `cam2`'s view (`observe_joints` / `home_joints`) once at startup, masks to `workspace_box` (ignoring off-table clutter such as chairs), finds the grey source crate (validated by physical size & aspect ratio), then finds the green kit and blue reject bins outside it, preflight-checks all three detected centres, and locks them into `stations` for the run. Does not require pre-measured bin `(x, y)` in `config/stations.json`.
- **Per-cycle observation (`--observe-camera cam2|cam1`)**:
  - `cam2` (default): parks aside each cycle, re-checks box centres (refuses > 6 cm drift), counts pieces, and populates `Scene.pieces` (table-frame `(x, y, yaw)` needed by `VisionIKPicker` / `--picker auto` fallback).
  - `cam1`: moves straight to hover over the grey box centre and counts pieces from the wrist camera (`count_pieces_wrist`, excluding dark gripper fingers at the top border). Faster and avoids parking aside every cycle, but does not produce table-frame piece `(x, y)` for `VisionIKPicker` fallback. Note: assumes the arm is hovering over the grey crate (a bare shaded white table without a crate can look grey).
- **Counts**: area / typical piece area per colour; scale comes from the crate itself. Check under the
  demo lighting: `python scripts/scene_perception.py --image frame.jpg --out overlay.jpg`. Touching same-colour pieces are
  estimated; pieces under something are not seen.

## Atlas inspection and full offline demo

```bash
uv run --no-project --with numpy --with opencv-python-headless --with pillow --with imageio-ffmpeg python scripts/demo_atlas.py
```

The demo writes an MP4, event log and seven JPEG pairs with regional scores under `runs/atlas-demo/<timestamp>/`.
The oracle picker and pile observations use true simulated positions. Staged defects change the rendered pixels.
The same OpenCV inspector used by the CLI sees only the JPEGs. The front view shows the screw and the back
shows the rail foot. Random shifts, noise and lighting changes exercise alignment. The demo includes one
unreachable pick, a closed-jaw scramble, two rejects and replacements. Inspection dwell and movement times
are illustrative. The simpler `--sim` smoke test still uses scripted picks and no camera inspection.

The pipeline defaults to `--inspector atlas` outside simulation. Supply `--atlas-root DIR` (default
`captures/defect-baselines`) with `blue/config.json`, `black/config.json` and `beige/config.json`. Each uses
the [branch schema](defect-baselines.md) with a front (cam2) and back (cam1) intact reference at the same
resolution as the cameras. Each reference pair must pass its own atlas before the run starts. Use textured,
colour-bearing housing anchors. The adapter matches aligned anchors against all three colours. Its provisional
limits are 25 mean absolute BGR levels per view and an 8-level gap to the next candidate. Validate these limits,
regions and per-feature thresholds on held-out physical parts before live use. Never use demo fixtures as calibration.

Both views must align for colour identification. A broken feature in either view rejects the piece. An ambiguous
pair is recaptured once, then the run stops if still inconclusive. Confidence here is a binary gate. Each pair
and detailed scores are saved in the run's `inspection/` folder. The older HTTP backend remains selectable.

## Run
```bash
bash scripts/run_groot_tunnel.sh                                                             # terminal 1: tunnel to groot-h100x2:5577 (droid_mix_3k)
export GROOT_API_TOKEN="$(ssh -F ~/.brev/ssh_config groot-h100x2 'cat ~/.groot_server_token')"
uv run python scripts/kitting_pipeline.py --sim --instruction "3 blue, 1 black, 1 beige"     # pure simulation, no network
uv run python scripts/kitting_pipeline.py --instruction "3 blue, 1 black, 1 beige" --detect-bins --check-only  # live read-only preflight + perception + VLA probe
uv run python scripts/kitting_pipeline.py --instruction "3 blue, 1 black, 1 beige"           # DRY RUN, live reads only
uv run python scripts/kitting_pipeline.py --instruction "3 blue, 1 black, 1 beige" --detect-bins --execute  # moves the arm
```
`--vla-mode` defaults to `droid` (`DroidGrootPicker`, `droid_mix_3k/checkpoint-3000` on `127.0.0.1:5577`, `oxe_droid_relative_eef_relative_joint`, prompt `"pick up the {color} terminal block"`, `320×240` 1 s 2-frame history, warm-started DLS IK inside workspace/joint/tilt/yaw/step caps, 2-turn close debounce + z-gate, and verified straight-up lift). Pass `--vla-mode native --groot-server 127.0.0.1:5562` for `new_embodiment` joint-space servers (`GrootPicker`). `.env` is auto-loaded when present.
- `PickPolicy`:
  - `DroidGrootPicker` (`--vla-mode droid`, default) / `GrootPicker` (`--vla-mode native`): closed-loop GR00T VLA policy.
  - `VisionIKPicker` (`--picker vision`): classical overhead colour-segmentation + oriented narrow-axis grasp + IK-verified straight-line descend/close/lift fallback, using `scene_perception.locate_pieces()` (`Scene.pieces`). Verifies the full transit → grasp → lift line before moving, prefers isolated pieces near the crate centre, and skips spots that previously missed.
  - `FallbackPicker` (`--picker auto`, default, or `--picker groot --fallback vision`): tries the active VLA (`DroidGrootPicker` or `GrootPicker`) first; if it times out, misses, fails IK, or loses the server (never on robot `SafetyError`/`CellError`/`RunInterrupted`), recovers safely to hover and hands the pick to `VisionIKPicker`. After `--vla-fallback-after` consecutive VLA failures (default `2`; `0` disables sticky switch), stays on `VisionIKPicker` for the rest of the run. If the GR00T server is unreachable at startup in `--picker auto`, starts directly in `VisionIKPicker` mode.
  - `ScriptedPicker` (`--picker scripted`): open-loop test/sim fallback (refused under `--execute`).
- `--execute` needs: `config/workspace_box.json`, `config/stations.json` (incl. `inspect_xyz`; measured bin `(x, y)` can be replaced at runtime by `--detect-bins`), `config/overhead_homography.json` (or `--homography-from-layout`),
  `--picker auto|groot|vision`, the atlas or HTTP inspector and someone at the emergency stop. Dry run simulates every motion on a virtual copy of the arm (`scripts/fake_cell.py`, using the live cell's real `capabilities()` joint limits and fitted tool offset).
Outputs: `runs/<ts>/events.jsonl` and `runs/<ts>/status.json` (phase, counts, elapsed; poll it from a UI).

## Open questions / before the first real run
- **Hover height**: 17 cm is measured from the grey box *floor* (tool z = 0.012 + 0.17 = 0.182 m), which is inside the sim demos' start
  height (0.19 +- 0.01). Measured from the rim it would be z = 0.297 m, and the UR3 cannot reach above ~0.20 m over the crate
  with the tool down (checked with IK). `hover_height_m` / `source_floor_z` in `config/stations.json`.
- **Check position** uses the measured base-frame TCP from `config/stations.json`. Preserve both `inspect_xyz`
  (metres) and `inspect_quat` (xyzw) when adding bin geometry. Both demos use this pose by default. Preflight
  checks reachability using the current tool offset. Verify the workspace includes z = 0.525191 m, the wrist
  sweep clears equipment and the held piece is visible before live use.
- "Head camera" is read as cam2 (overhead, on the mast).
- Teach `config/stations.json` (source/kit/reject xy, source floor and rim heights, optional `observe_joints`), calibrate the camera.
- Reset logic (NEEDS_RESET) is a stub: `NoReset` never resets.
- Nothing here has moved the real arm. Tests: `tests/test_ur_ik.py`, `tests/test_kitting_pipeline.py` (offline).

## Targeted scrambling experiment (offline only)

Run `python scripts/demo_scramble.py` with NumPy. The demo installs a reset hook on the virtual cell.
After one failed pick, it selects a visible piece of the missed colour, checks a lower approach and a
short inward slide with IK. At hover it closes the empty gripper and confirms no grip and a simulated width
of at most 2 mm. It keeps the jaws closed for the slide, returns to hover, opens and reobserves. The example beige piece starts 64 mm from the crate centre and ends 14 mm from it.
The normal picker, inspector and drop handle the next cycle. Hidden targets, blocked sweeps, insufficient
wall clearance and unreachable paths produce no scramble motion.

This experiment assumes known piece positions, a flat layer, circular footprints and sticking contact
on the top face. The 50 mm stroke cap and contact height are simulation assumptions. The camera currently
reports counts only. Live use would require individual piece localisation, measured finger and wall clearance,
contact monitoring and confirmation of actual displacement. The live reset hook remains disabled.
