# Cell setup: connect, test, and the state of the hardware

Last verified: **2026-12-12** (see [worklog](worklog.md)). Update this file when something changes.

## How it fits together
```
laptop (our Python + cell_api 0.4.0) --Wi-Fi, port 5560, team token--> gateway on the cell's Jetson --> UR3, gripper, cameras
```
Our code never talks to the robot directly. Every call goes to the **gateway**, which checks the token, speed, joint
limits and workspace before anything moves. The UR's own ports (29999, 30002, ...) are **not** reachable from the
laptop, which is expected.

| | |
|---|---|
| Gateway | `192.168.252.40:5560` on the event Wi-Fi ("DARE Campus Event"); it is the cell's Jetson (label on the table: "192.168.252.40 UR3 1") |
| Organisers' name for the cell | `UR3_1` (UR3, CB3 controller; the repo name says ur3e but the robot reports itself as `UR3`) |
| Token | the team captain has it. `export CELL_TOKEN=...`. Never commit or paste it (the repo is public) |
| Cameras | `cam1` USB webcam on the wrist (1280x720), `cam2` overhead Basler GigE (2840x2840) |
| Gripper | Damiao, opens to ~94.6 mm, closes to ~0.7 mm |
| Docs | <https://cell-api.readthedocs.io> |

## Connect and test (nothing moves)
1. Be on the event Wi-Fi. No cable or fixed IP needed. Turn other Wi-Fi/VPN off if the address stops answering.
2. `nc -zv 192.168.252.40 5560` should say *succeeded*.
3. `uv sync`, `scripts/fetch_examples.sh`, then:
   ```bash
   uv run python examples/check_cell.py --host "$CELL_HOST" --token "$CELL_TOKEN" --cameras cam1 cam2 --save
   ```
   Every part should say `ok`. It moves nothing. Re-run whenever something stops answering.

## First motion test (someone at the emergency stop!)
```bash
uv run python examples/first_steps.py --host "$CELL_HOST" --token "$CELL_TOKEN"
```
It moves the wrist joint 5 degrees and back at 0.1 rad/s, then opens/closes the gripper, then saves `cam1.jpg`. It asks
for `go` before each motion; Ctrl-C stops the arm. **Passed on 2026-12-12.**

Robot `mode` meaning: `ready` fine · `disabled` call `cell.enable()` · `protective_stop` check the arm is clear then
`cell.recover()` · `emergency_stop` someone physically releases it (code can't) · `freedrive` call `cell.freedrive(False)`.

## Current status
| Part | Status |
|---|---|
| Network / gateway | OK, ~32 ms per call |
| Robot | OK, mode `ready`. Home-ish pose seen: joints (deg) `[-89.4, -83.9, -88.4, -87.9, 85.0, -45.6]` |
| Gripper | OK (`nan mm` at idle before first use is normal) |
| `cam1` (wrist) | OK |
| `cam2` (overhead) | OK but **overexposed and out of focus**: see todo |
| Recording | ready, 105 GB free on the cell |
| Jogging (gamepad/SpaceMouse) | **off**: no controller plugged into the Jetson |
| Workspace box | **not set** on the gateway: nothing keeps the tool off the table except the operator |

## Todo / open issues
- [ ] **Workspace box.** Measure with `scripts/measure_workspace.py` (needs two people: one holds the arm in freedrive,
  one at the emergency stop). It writes `config/workspace.yaml`. The organisers must copy it to
  `cells/UR3_1/workspace.yaml` on the Jetson and restart the cell (`prepare_jetson.py UR3_1 --only connect --wifi`,
  then `systemctl --user restart cell`) before the gateway enforces it. Until then, our own code should refuse targets
  outside `config/workspace_box.json`.
- [ ] **cam2 focus and exposure.** Focus ring on the lens (by hand, lock it), and ask the organisers to add exposure
  settings under `cameras.cam2.settings` in `cells/UR3_1/cell.yaml` (e.g. `ExposureAuto`/`ExposureTime`, `GainAuto`;
  the exact names must be right for the Basler a2A2840-14gcPRO or the camera node stops), then restart the cell.
  Meanwhile, dim the light over the table.
- [ ] **Teleop controller.** Ask the organisers for a DualShock 3 or SpaceMouse for the Jetson, otherwise demonstrations
  are recorded by hand in freedrive (`examples/record_freedrive.py`).
- [ ] **First real keyboard-teleop run** ([teleop.md](teleop.md)): needs the workspace box first.
- [ ] Camera calibration (`cell.calibrate`) once exposure/focus are fixed: needs the workspace box.

## Notes
- After the cell has recorded a demonstration, `image()` returns the cameras' *dataset mode* frames (cam2: a centred
  2240x1680 crop at ~15 fps), not the full sensor. Check `img.shape`.
- `cell_api` is pinned to 0.4.0 (what the cells run). If the organisers announce a new one, bump `pyproject.toml`.
