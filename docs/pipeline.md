# Kitting pipeline shell and IK

`scripts/kitting_pipeline.py` is the outer loop: instruction -> pick -> inspect -> place, until the kit is right.
Built on the teammates' `scripts/motion_primitives.py` (taught home, `move_j`) and the existing GR00T client and Qwen inspector.

```
"2 blue, 2 black, 1 beige"
  -> preflight: every station pose reachable? inside the workspace box?   (nothing moves if not)
  -> loop until kit complete / 10 min / stop / too many misses:
       above source crate -> PICK (GR00T closed loop, or ScriptedPicker) -> holding? (gripper grip_detected)
       -> INSPECT (Qwen service: colour + defect -> kit | reject | return_to_source)
       -> PLACE: rise to travel height, joint transfer, descend, open, retreat
```
Scarcest colour first (2 beige in the bin). Counting follows the colour the inspector reports, not the one asked for.
Inspector errors fail safe: the block goes to the reject bin. After 3 missed grasps in a row the run stops.

## What the IK module is for (and not for)
The cell already has `move_l` / `move_j` and the policy outputs joint targets, so **IK is not what moves the arm**.
`scripts/ur_ik.py` (closed-form UR3, all 8 branches, nearest-solution selection, straight-line planning) is used to
**verify every path before the command is sent**, because the gateway enforces no workspace box (CLAUDE.md):
reachability (preflight), workspace box, tool above the table, joint limits, no elbow/wrist flip along a line.
It also lets the whole pipeline run offline (`--sim`, tests) and in dry run on the live cell.
Measured with the sim twin's layout: with the tool pointing down the UR3 reaches at most z = 0.20 m above the source crate
(0.26 above the kit bin), so the carry height is 0.19 m. If the bin positions change, the preflight says what no longer fits.

## Run
```bash
python scripts/kitting_pipeline.py --sim --instruction "2 blue, 2 black, 1 beige"      # pure simulation, no network
CELL_TOKEN=... python scripts/kitting_pipeline.py --instruction "..." --picker groot --inspector http   # DRY RUN, live reads only
CELL_TOKEN=... python scripts/kitting_pipeline.py --instruction "..." --execute                         # moves the arm
```
`--execute` needs `config/workspace_box.json`, `config/stations.json` and "someone at the emergency stop". Dry run
simulates every motion on a virtual copy of the arm (`scripts/fake_cell.py`) and sends nothing to the cell.
Outputs: `runs/<ts>/events.jsonl` (one line per event) and `runs/<ts>/status.json` (latest phase, counts; poll it from a UI).

## Before the first real run (not done yet)
- Teach the stations: `config/stations.json` with `source_xy`, `kit_xy`, `reject_xy`, `*_top_z` (rim heights),
  optionally `inspect_joints`. Until it exists the numbers are the **sim twin's** and `--execute` refuses.
- The tool heading `yaw` is the one the sim demos started with. The policy was trained on sim data (OpenArm gripper).
- Nothing here has moved the real arm. Tests: `tests/test_ur_ik.py`, `tests/test_kitting_pipeline.py` (30, offline).
