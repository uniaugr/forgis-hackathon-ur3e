# forgis-hackathon-ur3e

Team repository for the Forgis × NVIDIA Physical AI Hackathon (UR3 cell at `192.168.252.40`).

## Setup

Requires Python 3.10+ and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
cp .env.example .env   # add your CELL_TOKEN (never commit .env!)
```

## Freedrive and workspace measurement

With the robot stationary and ready, clear the area around the arm and have a second person at the emergency stop.

```bash
uv run --env-file .env python scripts/measure_workspace.py --who "Your Name"
```

Type `go` when prompted to enter freedrive. Press Enter to capture a tool point and `u` to undo a point. After
capturing at least two points beyond the starting position, press `q` to exit freedrive and save the workspace box
to `config/workspace_box.json` and `config/workspace.yaml`. Press Ctrl+C to cancel the measurement.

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
