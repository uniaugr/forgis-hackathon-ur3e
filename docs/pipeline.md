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
   HOVER    IK to the grey box centre, 3 cm above its rim (tool down)
   PICK     the VLA grasps that colour; then ALWAYS back to the hover pose
            failed -> gripper open, retry from OBSERVE (colour re-chosen; a colour failing twice in a row is deprioritised)
   CHECK    held piece to the head camera (taught pose) -> Qwen: colour + defect -> kit | reject | return_to_source
   PLACE    centre of the destination box (as detected), drop, back to the hover pose above the grey box
```
Pieces are counted by the colour the inspector reports, not the one asked for. Inspector errors fail safe: reject bin.

## IK: what it is for (and not for)
The cell has `move_l` / `move_j` and the policy outputs joint targets, so **IK does not move the arm**. `scripts/ur_ik.py`
(closed form, 8 branches, nearest-solution choice, straight-line planner) **verifies every path before the command is sent**,
because the gateway enforces no workspace box: reachability, workspace box, tool above the table, joint limits, no elbow/wrist
flip along a line. It also lets the pipeline run offline (`--sim`, tests) and as a dry run.
Reach (sim-twin layout, tool down): at most z = 0.20 m above the source crate, so the carry height is 0.19 m. The pre-flight
re-checks reachability for the *detected* box centres every cycle and refuses what does not fit.

## Perception (`scripts/scene_perception.py`)
Classical colour segmentation on the head camera (cam2), no model. Needs the arm OUT of view (it is grey like the crate).
- **Calibration** (not done yet): `python scripts/calibrate_overhead.py` (freedrive the tip onto 6 marks, then click them in the
  image) -> `config/overhead_homography.json`, pixel -> base xy. One plane height only: a few cm of parallax remain for boxes at
  other rim heights.
- **Boxes**: green = kit, blue = reject (searched near their nominal place), grey = source crate (hull of the blob, must look
  like the crate: aspect and size, else the view is "unreliable" and the run stops after 2 tries, never guesses).
  A detected centre farther than 6 cm from its nominal place is refused. A box not found keeps its nominal place and is noted.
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
`--execute` needs: `config/workspace_box.json`, `config/stations.json` (incl. `inspect_joints`), `config/overhead_homography.json`,
and "someone at the emergency stop". Dry run simulates every motion on a virtual copy of the arm (`scripts/fake_cell.py`).
Outputs: `runs/<ts>/events.jsonl` and `runs/<ts>/status.json` (phase, counts, elapsed; poll it from a UI).

## Open questions / before the first real run
- "3 cm high" is read as 3 cm above the grey box rim (`hover_above_rim_m`, tool z 0.157 m). The sim demos start at z = 0.19 m
  (+-1 cm), so the policy has only seen that height: either set `hover_above_rim_m` to 0.063 or regenerate data from the hover pose.
- "Head camera" is read as cam2 (overhead, on the mast). The taught `inspect_joints` pose holds the piece in its view.
- Teach `config/stations.json` (source/kit/reject xy, rim heights, `inspect_joints`, optional `observe_joints`), calibrate the camera.
- Reset logic (NEEDS_RESET) is a stub: `NoReset` never resets.
- Nothing here has moved the real arm. Tests: `tests/test_ur_ik.py`, `tests/test_kitting_pipeline.py` (offline).
