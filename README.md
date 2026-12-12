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

## Collect front and back image pairs

```bash
uv run --env-file .env python scripts/collect_defect_pairs.py
```

Open [the local collector](http://127.0.0.1:8095). Hold the terminal block in the gripper toward the head camera and use **Preview both cameras** to check that the head camera (`cam2`) sees the front and the wrist camera (`cam1`) sees the back. **Capture both views** requests one frame from each camera in parallel. Review the stills, retake both if needed, and save with the piece ID, geometry, color, and condition. Use the same ID for repeat captures of one physical piece.

The collector reads camera frames only. Each saved pair has the original `front.jpg` and `back.jpg` and a `metadata.json` with labels, camera names, and capture times under `captures/defect-pairs/`. Assign the dataset split by physical piece so all repeats of the same piece stay together.

To try the interface with two saved JPEGs, run `uv run python scripts/collect_defect_pairs.py --demo front.jpg back.jpg`. Demo pairs default to `captures/defect-pairs-demo/`. Use `--port` and `--output` to select another local port or capture folder.
