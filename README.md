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
| [docs/worklog.md](docs/worklog.md) | What each of us did and found, newest first. Add an entry when you finish something |
| [docs/challenge-summary.md](docs/challenge-summary.md) | The brief, scoring and rules in one page |
| `scripts/` | Our own tools: `keyboard_teleop.py`, `measure_workspace.py`, `check_kinematics.py`, `fetch_examples.sh` |
| `tests/` | Offline tests of the teleop maths (`python tests/test_teleop_math.py`) |
| `config/` | Measured values for the cell, shared (workspace box) |
| `CLAUDE.md` | Rules for anyone (or any AI assistant) working in this repo, safety first |

The organisers' original material (CAD, challenge docs) is **not** committed: keep your copy in
`Challenge_3_Switchgear_kitting/` (gitignored).

## Quick start

```bash
git clone git@github.com:uniaugr/forgis-hackathon-ur3e.git && cd forgis-hackathon-ur3e
uv sync                                  # Python >= 3.10 and cell_api 0.4.0 (pyproject.toml)
export CELL_HOST=192.168.252.40          # the cell's gateway on the event Wi-Fi
export CELL_TOKEN=...                    # ask the team captain. Never commit it
scripts/fetch_examples.sh                # the organisers' examples into examples/
uv run python examples/check_cell.py --host "$CELL_HOST" --token "$CELL_TOKEN" --cameras cam1 cam2 --save
```

`check_cell.py` moves nothing. Anything that moves the arm needs someone at the emergency stop: read
[CLAUDE.md](CLAUDE.md) first.

No `uv`? `python3 -m venv .venv && source .venv/bin/activate && pip install -e .` works too (Python 3.10+).

## Working together

- One branch per person or topic (`name/topic`), merge to `main` by pull request, even a small one.
- Keep `main` runnable: it is what we demo from.
- Don't commit tokens, `.env`, big datasets or model checkpoints (episodes go through the cell's own upload; see
  the cell-api docs, "Recording demonstrations").
