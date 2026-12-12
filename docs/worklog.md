# Worklog (newest first)

One entry per piece of work: who, what, what we found, what's next. Keep it short.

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
