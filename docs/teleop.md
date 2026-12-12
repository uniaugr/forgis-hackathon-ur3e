# Keyboard teleoperation (collecting demonstrations)

`scripts/keyboard_teleop.py` drives the UR3 from a laptop keyboard and can record demonstrations on the cell. The cell
has no keyboard input (its jogging is for a DualShock 3 / SpaceMouse plugged into the Jetson), so the script does the
Cartesian control on the laptop and streams joint targets through cell_api's **servo**
([docs](https://cell-api.readthedocs.io/en/latest/servo/)).

> Teleop is how we **collect** training data. In the judged demo, teleoperating or touching a part disqualifies the run.

## How it works
- A key press nudges a *target* tool pose (5 mm by default, `+`/`-` change it). The target is clamped to the
  workspace box and never runs more than 3 cm / 15 degrees ahead of the arm.
- Every 0.1 s a damped-least-squares IK (`scripts/ur_kinematics.py`, UR3 DH parameters, tool offset fitted from the
  cell's own `tcp_pose`) plans the next second as timed joint targets and sends it with `cell.servo(...)`.
- Safety nets: joint speed capped at 0.35 rad/s (the cell allows 0.5), singularity detection, the path must stay in the
  box, the arm must follow the commands (else it stops), and the cell's servo ends by itself 1 s after the last batch,
  so if the script or the network dies, the arm stops.
- The gripper and the recording calls run in threads so the servo keeps being fed.

## Before the first real run (checklist)
1. Someone at the emergency stop, the table around the arm clear.
2. **Workspace box measured**: `scripts/measure_workspace.py` (writes `config/workspace_box.json`). The teleop script
   refuses to move the arm without it. The tool must start inside the box.
3. `uv run python scripts/check_kinematics.py` (read-only): must say `OK`.
4. `uv run python tests/test_teleop_math.py` (offline): all `ok`.
5. **Dry run** (reads the real arm, sends nothing, the display shows the simulated motion):
   ```bash
   export CELL_HOST=192.168.252.40 CELL_TOKEN=...
   uv run python scripts/keyboard_teleop.py --dry-run
   ```
   Press the keys and check that `w` increases x, `a` increases y, `e` raises z (see the key table).
6. Real run, **smallest step first** (`-` until `step 2 mm`), slow speed (the default):
   ```bash
   uv run python scripts/keyboard_teleop.py --task "pick the blue block from the source bin and place it in the kit bin"
   ```
   It asks for Enter before it starts the servo. Run it in a real terminal (not an IDE's output pane).

## Keys
| Key | Action |
|---|---|
| `w` / `s` | +x / -x (forward / back: +x is away from the robot base's origin along the base x axis) |
| `a` / `d` | +y / -y |
| `e` / `c` (or up / down arrows) | up / down |
| `[` / `]` | yaw the tool |
| `o` / `g` | gripper open / grip |
| `+` / `-` | bigger / smaller step (2, 5, 10, 20 mm) |
| `Tab` | slow (3 cm/s) / fast (8 cm/s) |
| `r` | start recording an episode (needs `--task`) |
| `1` / `2` / `3` | stop recording: keep as success / keep as failure / discard |
| `space` or `Esc` | hold here |
| `h` | print the key list |
| `Q` (shift-q) | quit (the arm holds where it is). `Ctrl-C` stops the arm and quits |

Tapping a key is precise; holding it makes the terminal repeat the key (after a delay of ~0.5 s on macOS, adjustable
in System Settings > Keyboard), and the arm moves smoothly while repeats keep coming and stops a moment after you
release.

## Recording demonstrations
- `--task` is the dataset's task text for every episode of this run: describe what the demonstration does, in words
  ("pick a blue block and place it in the kit bin", "pick the defective block and place it in the reject bin").
  Restart with another `--task` for a different task.
- `r` starts the episode: the cameras switch to dataset mode, which takes a few seconds, wait for `record start:` in
  the status line before you move. The frames before and after the motion are in the episode too.
- Finish with `1` (success), `2` (failure) or `3` (discard). Episodes are uploaded within minutes. Reading them back:
  <https://cell-api.readthedocs.io/en/latest/episodes/> and `examples/read_episode.py`.
- An episode stops by itself after 10 minutes. Quitting the script while recording leaves the episode recording on
  the cell: stop it with `cell.record_stop(...)`.

## Not tested on the real arm yet (be careful, report what you see)
- The motion itself: the kinematics match the robot at the current pose, and the maths is tested offline
  (`tests/`), but the first run of the servo from the keyboard is still to be done with someone at the emergency stop.
- Whether the cell accepts gripper commands while the servo runs (the docs only say moves and freedrive are refused).
- Recording together with the servo (the docs say it records whatever moves the arm).
- Image quality: fix the overhead camera's focus/exposure first ([cell-setup](cell-setup.md)), or the dataset is poor.
