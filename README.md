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

Open [the local collector](http://127.0.0.1:8095). Hold the terminal block in the gripper toward the head camera and use **Preview both cameras** to check that the head camera (`cam2`) sees the front and the wrist camera (`cam1`) sees the back. **Capture both views** requests one frame from each camera in parallel. Review the stills and retake both if needed.

Choose one color. Blue is selected when the page opens, and the current color carries over to the next pair. Tick **Defective** for a damaged piece and **Validation set** to reserve a piece for validation. Both of those checkboxes clear after saving. Use the same validation choice for all repeats of a physical piece. An unchecked Validation set box saves the pair as unassigned.

Use **Open gripper** and **Close gripper** below the camera views. Confirm the area is clear and someone is at the emergency stop before using either command.

Each saved pair has an automatic name based on its UTC capture time and a unique suffix. Its folder under `captures/defect-pairs/` contains the original `front.jpg` and `back.jpg` and a `metadata.json` with labels, camera names, and capture times.

To try the interface with two saved JPEGs and simulated gripper commands, run `uv run python scripts/collect_defect_pairs.py --demo front.jpg back.jpg`. Demo pairs default to `captures/defect-pairs-demo/`. Use `--port` and `--output` to select another local port or capture folder.
