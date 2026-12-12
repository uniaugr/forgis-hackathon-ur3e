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

## Terminal block defect inspection

The [defect baseline guide](docs/defect-baselines.md) covers inspecting saved front and back images with an OpenCV atlas, EfficientAD, or both. It includes data preparation, calibration, training and CLI examples.

## Episode recording

Run these commands from the repo root. The recording scripts use `CELL_TOKEN`
from your environment or read `key.txt` from the parent workspace.

For grasp demonstrations, plug the controller into the cell computer and leave
jogging off before starting the script. Check the straight-line path to Grasp
Home and have someone at the emergency stop.

```bash
uv run python scripts/record_episode.py jog
```

At the prompt, enter `1` for `blue`, `2` for `black`, or `3` for `brown`.
The script verifies Grasp Home before recording. Wait for the message that
jogging is enabled, then drive with the controller. Press **Enter** on the
laptop to stop jogging, check that the return path is clear, and enter
`0` for failure or `1` for success. The cell saves the labeled episode and queues it for
upload before the arm returns to Grasp Home. Reset the part and gripper for
the next demonstration.

For a recorder-only check that sends no jogging or motion commands:

```bash
uv run python scripts/check_recording.py
```

Press **Enter** to save the stationary test episode. Check upload progress
with `uv run python scripts/record_episode.py status`. To get completed
upload URLs, use `uv run python scripts/record_episode.py urls`.
