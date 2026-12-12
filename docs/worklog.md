# Worklog (newest first)

One entry per piece of work: who, what, what we found, what's next. Keep it short.

## 2026-12-12: first connection to the cell (Joseph)
- Cell gateway is `192.168.252.40:5560` on the event Wi-Fi. Reachable from a laptop on `192.168.252.x`.
- `check_cell.py`: all `ok` (UR3, mode `ready`, gripper, cam1 1280x720, cam2 2840x2840, recording).
- `first_steps.py`: passed with someone at the emergency stop. Wrist moved +5 deg and back; gripper 94.6 mm open,
  0.7 mm closed; cam1 image saved.
- Found: cam2 overexposed/blurry; no workspace box on the gateway; no teleop controller on the Jetson.
- Added: this repo's structure (README, CLAUDE.md, docs/, scripts/measure_workspace.py, config/).
- Next: measure the workspace box (`scripts/measure_workspace.py`) and hand `config/workspace.yaml` to the organisers;
  fix cam2 focus/exposure; decide how we record demonstrations (controller vs freedrive).
