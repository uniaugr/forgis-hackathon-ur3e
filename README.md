# forgis-hackathon-ur3e

Team repository for the Forgis × NVIDIA Physical AI Hackathon (UR3 cell at `192.168.252.40`).

## Setup

Requires Python 3.10+ and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
cp .env.example .env   # add your CELL_TOKEN (never commit .env!)
```

## Live Camera Stream Viewer

View `cam1` (wrist) and `cam2` (overhead) side by side. Read-only — does not move the robot.

```bash
uv run python scripts/camera_view.py
```

Useful options:

```bash
uv run python scripts/camera_view.py --cameras cam2 --zoom   # overhead cam with 1:1 focus zoom
uv run python scripts/camera_view.py --no-window             # print FPS, sharpness & clipping in terminal
uv run python scripts/camera_view.py --height 360            # smaller window for small screens
```

### Window Controls

| Key / Action | Effect |
|---|---|
| **Click** on a camera | Move the yellow focus/zoom box onto the blocks |
| **`z`** | Toggle 1:1 native-pixel zoom strip |
| **`h`** | Toggle sharpness & exposure HUD overlay |
| **`s`** | Save full-resolution snapshot(s) to `captures/` |
| **`r`** | Reset peak sharpness counter |
| **`q`** or **`Esc`** | Quit |

## Leader-arm teleop

Drive the UR3e from a LeRobot SO-101 leader arm (design: `docs/teleop_leader.md`). Joint-to-joint, the tool pitch
held at its engage value, engaged by a clutch: only the leader's motion while engaged is copied, so engaging never
jumps. **Someone stays at the e-stop for every non-dry run.**

1. Plug the leader into the laptop (`ls /dev/tty.usbmodem*`); the laptop reaches the cell over the event's Wi-Fi.
2. In `teleop.json`, set `port` and `leader_id` (the leader's lerobot calibration in
   `~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/`). `CELL_TOKEN` comes from `.env`.
3. Dry run (no servo): move each leader joint and check that the right UR target moves the right way; fix the signs
   in `sign_scale`, and the gripper direction with `gripper.invert`.
4. Teleop. First live run with `"max_speed_rad_s": 0.3`.

```bash
uv run python teleop.py --dry      # leader angles -> UR targets, nothing moves
uv run python teleop.py            # teleop
uv run python teleop.py selftest   # checks of the pure logic, no hardware
```

| Key | Effect |
|---|---|
| **Space** | Engage (the arm follows the leader from here) / disengage (the arm stops where it is) |
| **`c`** | While disengaged, with the leader posed by eye like the UR: saves that shape (`leader_offset` in `teleop.json`) |
| **`q`** or Ctrl-C | Disengage and quit |

Leader `shoulder_pan`, `shoulder_lift`, `elbow_flex` and `wrist_roll` drive UR base, shoulder, elbow and wrist3; wrist1
keeps the tool pitch, wrist2 is held, the leader's `wrist_flex` is unused. The gripper closes above
`gripper.close_above` and opens below `gripper.open_below`. The arm holds ("holding, elbow ..." / "shoulder ..." / "floor ...";
base and wrist3 still follow pan and roll) rather than step closer to a singularity; move the leader back and it follows again. Once a shape is saved (`c`),
every Space first drives the leader's own motors (slowly, ~35°/s) into the UR's current shape, pan to wrist_flex,
then switches them off: the UR never moves for this. Knobs in `teleop.json`: `rate_hz`, `lookahead_s` (0.15 for Wi-Fi;
~0.06 on Ethernet), `max_speed_rad_s`, `sign_scale` (its `wrist_flex` only for shape matching), `gripper`, `singularity_margin`, `floor_z_m` (the lowest TCP height, m, base frame: just above the table, so
the tool never presses on it and trips a protective stop); `--port`, `--leader-id`, `--config` override the file.
