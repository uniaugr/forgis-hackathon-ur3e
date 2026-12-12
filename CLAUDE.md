# Rules for working in this repo

A real robot (UR3) is controlled from this code. Read this before running anything.

## Safety
- **Never move the arm** (`move_j`, `move_l`, `servo`, `jog`, `freedrive`, gripper) unless the person running it
  says someone is at the emergency stop and the area around the arm is clear. Read-only calls (`state()`,
  `capabilities()`, `image()`, `check_cell.py`) are fine.
- The cell currently has **no workspace box** enforced by the gateway (see docs/cell-setup.md). Until it does,
  keep moves slow and small, and don't send targets near the table or the walls.
- A move waits until done. In your own code catch `KeyboardInterrupt` and call `cell.stop()`: Ctrl-C alone does
  not stop the arm.

- `scripts/keyboard_teleop.py` refuses to move the arm without `config/workspace_box.json`. Don't remove that check.
  Try new teleop changes with `--dry-run` and `tests/test_teleop_math.py` before the real arm.

## Secrets
- The team token is only in the `CELL_TOKEN` environment variable or an untracked `.env`. Never write it into a
  file, a commit, a log, an issue or a chat. The repo is public.

## Conventions
- Python >= 3.10, deps in `pyproject.toml` (`uv sync`). `cell_api` is pinned to the version the cells run (0.4.0).
- The cell's gateway is `192.168.252.40:5560` (event Wi-Fi). Cameras: `cam1` = wrist, `cam2` = overhead.
- Update docs/cell-setup.md when the state of the hardware changes, and add a docs/worklog.md entry.
- Organisers' challenge material stays local (gitignored), don't commit it.
