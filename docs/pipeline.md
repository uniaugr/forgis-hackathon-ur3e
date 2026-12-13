# Kitting pipeline shell and IK

`scripts/kitting_pipeline.py` is the outer loop: colour recipe -> observe -> choose -> pick -> check -> place, until the kit is right.
Built on the teammates' `scripts/motion_primitives.py` (taught home, `move_j`), the GR00T client and the Qwen inspector.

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
            failed -> gripper open, retry from OBSERVE (colour re-chosen; a colour failing twice in a row is deprioritised)
   CHECK    held piece to the fixed check position (always by IK; position NOT DECIDED YET) -> Qwen: colour + defect -> kit | reject | return_to_source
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
- Three consecutive misses or no visible requested colours trigger the reset hook. The default stops at
  `needs_reset`. A custom hook can request at most two resets per run, each followed by a fresh observation.

## IK: what it is for (and not for)
The cell has `move_l` / `move_j` and the policy outputs joint targets, so **IK does not move the arm**. `scripts/ur_ik.py`
(closed form, 8 branches, nearest-solution choice, straight-line planner) **verifies every path before the command is sent**,
because the gateway enforces no workspace box: reachability, workspace box, tool above the table, joint limits, no elbow/wrist
flip along a line. Sampled joint transfers must also keep the tool above the highest rim plus release clearance.
These checks do not model arm links, the carried piece, the mast or other equipment. The solver also lets the pipeline run offline (`--sim`, tests) and as a dry run.
Reach (sim-twin layout, tool down): at most z = 0.20 m above the source crate, so the carry height is 0.19 m. The pre-flight
re-checks reachability for the *detected* box centres every cycle and refuses what does not fit.

## Perception (`scripts/scene_perception.py`)
Classical colour segmentation on the head camera (cam2), no model. Needs the arm OUT of view (it is grey like the crate).
- **Calibration** (not done yet): `python scripts/calibrate_overhead.py` (freedrive the tip onto 6 marks, then click them in the
  image) -> `config/overhead_homography.json`, pixel -> base xy. One plane height only: a few cm of parallax remain for boxes at
  other rim heights.
- **Boxes**: green = kit, blue = reject (searched near their nominal place), grey = source crate (hull of the blob, must look
  like the crate: aspect and size, else the view is "unreliable" and the run stops after 2 tries, never guesses).
  A detected centre farther than 6 cm from its nominal place is refused. Any missing box makes the whole observation unreliable. Nominal coordinates are for diagnostics only.
- **Counts**: area / typical piece area per colour; scale comes from the crate itself. Tuned on ONE real frame
  (`captures/real_ref/cam2_live.jpg`: 3 blue, 2 beige found; black was inflated by the gripper in that frame). Check under the
  demo lighting: `python scripts/scene_perception.py --image frame.jpg --out overlay.jpg`. Touching same-colour pieces are
  estimated; pieces under something are not seen.

## Run
```bash
python scripts/kitting_pipeline.py --sim --instruction "3 blue, 1 black, 1 beige"       # pure simulation, no network
CELL_TOKEN=... python scripts/kitting_pipeline.py --instruction "..." --picker groot --inspector http   # DRY RUN, live reads only
CELL_TOKEN=... python scripts/kitting_pipeline.py --instruction "..." --execute                         # moves the arm
```
`--execute` needs: `config/workspace_box.json`, `config/stations.json` (incl. `inspect_xyz`), `config/overhead_homography.json`,
the GR00T picker, the HTTP inspector and someone at the emergency stop. The station file must include
`source_xy`, `kit_xy`, `reject_xy`, `source_floor_z`, `source_top_z`, `kit_top_z`, `reject_top_z` and `inspect_xyz` for execution. Dry run simulates every motion on a virtual copy of the arm (`scripts/fake_cell.py`).
Outputs: `runs/<ts>/events.jsonl` and `runs/<ts>/status.json` (phase, counts, elapsed; poll it from a UI).

## Open questions / before the first real run
- **Hover height**: 17 cm is measured from the grey box *floor* (tool z = 0.012 + 0.17 = 0.182 m), which is inside the sim demos' start
  height (0.19 +- 0.01). Measured from the rim it would be z = 0.297 m, and the UR3 cannot reach above ~0.20 m over the crate
  with the tool down (checked with IK). `hover_height_m` / `source_floor_z` in `config/stations.json`.
- **Check position**: not decided. `inspect_xyz` (+ `inspect_yaw`, or a full `inspect_quat` for a tilted tool) in `config/stations.json`;
  it is always reached by IK (`Arm.go_T`: rise if low, solve, verified joint transfer) and is part of the pre-flight reachability check.
  Until it is set, `--execute` refuses; dry run / `--sim` check from wherever the arm is and log a note. Pick it so the held piece
  is in cam2's view (and in reach: tool-down height must be <= ~0.20 m near the crate, more nearer the base).
- "Head camera" is read as cam2 (overhead, on the mast).
- Teach `config/stations.json` (source/kit/reject xy, rim heights, `inspect_xyz`, optional `observe_joints`), calibrate the camera.
- Reset logic (NEEDS_RESET) is a stub: `NoReset` never resets.
- Nothing here has moved the real arm. Tests: `tests/test_ur_ik.py`, `tests/test_kitting_pipeline.py` (offline).

## Targeted scrambling experiment (offline only)

Run `python scripts/demo_scramble.py` with NumPy. The demo installs a reset hook on the virtual cell.
After three failed attempts, it selects a visible, still-needed piece, checks a lower approach and a
short inward slide with IK, then returns to hover and reobserves. It never closes the gripper during
the slide. The example beige piece starts 64 mm from the crate centre and ends 14 mm from it.
The normal picker, inspector and drop handle the next cycle. Hidden targets, blocked sweeps, insufficient
wall clearance and unreachable paths produce no scramble motion.

This experiment assumes known piece positions, a flat layer, circular footprints and sticking contact
on the top face. The 50 mm stroke cap and contact height are simulation assumptions. The camera currently
reports counts only. Live use would require individual piece localisation, measured finger and wall clearance,
contact monitoring and confirmation of actual displacement. The live reset hook remains disabled.
