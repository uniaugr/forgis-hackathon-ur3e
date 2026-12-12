# forgis-hackathon-ur3e

Our team's code for the **Forgis × NVIDIA Physical AI Hackathon, Challenge 3: switchgear kitting**, on a UR3 cell.

The robot sorts 20 DIN-rail terminal blocks (blue / black / beige, 7 defective) from a source bin into a kit bin
(by colour, per instruction) or a reject bin (defects), ideally with a learned policy. See
[docs/challenge-summary.md](docs/challenge-summary.md).

## Where things are

| | |
|---|---|
| [docs/cell-setup.md](docs/cell-setup.md) | **Start here.** How to connect to the cell, test it, and the known state of the hardware |
| [docs/teleop.md](docs/teleop.md) | Keyboard teleop and demonstration recording: how it works, checklist, keys |
| [docs/data-pipeline.md](docs/data-pipeline.md) | Shared LeRobot v2.1 + GR00T N1.7 dataset contract (sim + Cosmos + real) and Brev training script |
| [docs/defect-inspection.md](docs/defect-inspection.md) | Stage 3 Qwen3.8-27B defect & color inspection service on `pf-pc27` and laptop client usage |
| [docs/worklog.md](docs/worklog.md) | What each of us did and found, newest first. Add an entry when you finish something |
| [docs/challenge-summary.md](docs/challenge-summary.md) | The brief, scoring and rules in one page |
| `scripts/` | Our own tools: `sim_ur3_kitting.py`, `lerobot_export.py`, `train_gr00t_n17.sh`, `defect_inspector_server.py`, `defect_inspector_client.py`, `setup_pf_inspector.sh`, `keyboard_teleop.py`, `measure_workspace.py`, `check_kinematics.py`, `watch_state.py`, `fetch_examples.sh` |
| `tests/` | Offline tests (`uv run python tests/test_teleop_math.py`, `uv run python tests/test_lerobot_export.py`, `uv run python tests/test_defect_inspector.py`) |
| `config/` | Shared cell config (`sim_layout.json`, workspace box) and `gr00t_ur3_modality.py` (GR00T N1.7 embodiment config) |
| `CLAUDE.md` | Rules for anyone (or any AI assistant) working in this repo, safety first |

The organisers' original material (CAD, challenge docs) is **not** committed: keep your copy in
`Challenge_3_Switchgear_kitting/` (gitignored).

## Quick start

```bash
git clone git@github.com:uniaugr/forgis-hackathon-ur3e.git && cd forgis-hackathon-ur3e
brew install uv                          # once (macOS); other systems: https://docs.astral.sh/uv/
uv sync                                  # creates .venv with Python 3.12 + cell_api 0.4.0 (pyproject.toml, uv.lock)
cp .env.example .env                     # put the team token in .env (gitignored). Ask the team captain
scripts/fetch_examples.sh                # the organisers' examples into examples/
uv run --env-file .env python scripts/check_kinematics.py                  # read-only: our scripts read .env
set -a; source .env; set +a              # or load .env into this terminal, for the organisers' examples:
uv run python examples/check_cell.py --host "$CELL_HOST" --token "$CELL_TOKEN" --cameras cam1 cam2 --save
```

Our scripts read `CELL_HOST` and `CELL_TOKEN` from the environment: run them as
`uv run --env-file .env python scripts/<script>.py`, or load `.env` into your terminal once as above and drop
`--env-file`.

`check_cell.py` moves nothing. Anything that moves the arm needs someone at the emergency stop: read
[CLAUDE.md](CLAUDE.md) first.

No `uv`? Python 3.10+: `python3 -m venv .venv && source .venv/bin/activate && pip install "cell-api[images] @ https://github.com/corentinplumet/cell-api/archive/refs/tags/v0.4.0.zip"`.

## Working together

- One branch per person or topic (`name/topic`), merge to `main` by pull request, even a small one.
- Keep `main` runnable: it is what we demo from.
- Don't commit tokens, `.env`, big datasets or model checkpoints (episodes go through the cell's own upload; see
  the cell-api docs, "Recording demonstrations").
