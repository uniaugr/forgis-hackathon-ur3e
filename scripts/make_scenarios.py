#!/usr/bin/env python3
"""Write the sim scenario grid for colour-conditioned pick-and-lift episodes.

60 scenarios = 6 pile sizes (5..10 blocks) x 10 colour mixes. Four more factors rotate across them so none is tied
to a pile size or a colour mix: pile shape, look (lighting + clutter), share of missing-screw blocks, bin/start jitter.

Each scenario is a copy of config/sim_layout.json with its own block roster, pile-drop settings, lighting ranges,
clutter and jitter, plus the generator flags it needs (colours present, clean fraction, seed). The generator
(scripts/sim_ur3_kitting.py) is not changed. scripts/run_scenarios.py runs the grid.

  python3 scripts/make_scenarios.py              # writes config/scenarios/S01.json ... S60.json + scenarios.json
  python3 scripts/make_scenarios.py --print      # also prints the scenario table (markdown)
  python3 scripts/make_scenarios.py --start-z 0.17 --seed-base 40000 --out config/scenarios_z17
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

COLOURS = ["blue", "black", "beige"]
VARIANT = {"blue": "rs878_blue", "black": "rs878_black", "beige": "wtn4_beige"}  # defect variant: + "_missing_screw"
PILE_SIZES = [5, 6, 7, 8, 9, 10]
MIXES = [
    "bal",
    "dom-blue", "dom-black", "dom-beige",
    "rare-blue", "rare-black", "rare-beige",
    "pair-blue+black", "pair-black+beige", "pair-blue+beige",
]
PILE_NAMES = ["spread", "natural", "stacked", "clustered"]
LOOK_NAMES = ["plain", "default", "dim", "bright-busy"]
DEFECT_LEVELS = [0.0, 0.2, 0.4]
JITTER_NAMES = ["calibrated", "wide"]

# Overrides of layout["jumble"] (how the pile is dropped and settles). "natural" = the calibrated default.
PILES = {
    "spread": {"layers": 1, "upper_layer_fraction": 0.0, "tilt_deg_sigma": 5.0},
    "natural": {},
    "stacked": {"layers": 2, "upper_layer_fraction": 0.5, "tilt_deg_sigma": 14.0},
    "clustered": {"grid": [3, 4], "wall_margin_m": 0.05},
}
# light = factor on every dome / rect / distant intensity (range and fixed value); clean = --clean-fraction.
LOOKS = {
    "plain": {"light": 1.0, "clutter": False, "num_props": None, "clean": 0.5},
    "default": {"light": 1.0, "clutter": True, "num_props": None, "clean": 0.2},
    "dim": {"light": 0.6, "clutter": True, "num_props": None, "clean": 0.0},
    "bright-busy": {"light": 1.4, "clutter": True, "num_props": 10, "clean": 0.0},
}
WIDE_JITTER = {"box_pos_m": 0.025, "box_yaw_deg": 12.0, "start_xy_m": 0.025, "start_z_m": 0.015, "start_yaw_rad": 0.12}

SEED_BASE = 20000
EPISODES_PER_SCENARIO = 10


def _split(n: int, k: int, rot: int) -> list[int]:
    out = [n // k] * k
    for i in range(n % k):
        out[(i + rot) % k] += 1
    return out


def colour_counts(n: int, mix: str, rot: int) -> dict[str, int]:
    c = dict.fromkeys(COLOURS, 0)
    if mix == "bal":
        c.update(zip(COLOURS, _split(n, 3, rot)))
    elif mix.startswith("dom-"):
        d = mix[4:]
        c[d] = round(0.6 * n)
        c.update(zip([x for x in COLOURS if x != d], _split(n - c[d], 2, rot)))
    elif mix.startswith("rare-"):
        r = mix[5:]
        c[r] = 1
        c.update(zip([x for x in COLOURS if x != r], _split(n - 1, 2, rot)))
    elif mix.startswith("pair-"):
        a, b = mix[5:].split("+")
        c.update(zip([a, b], _split(n, 2, rot)))
    else:
        raise ValueError(mix)
    assert sum(c.values()) == n, (n, mix, c)
    return c


def defect_counts(counts: dict[str, int], level: float) -> dict[str, int]:
    """Missing-screw blocks, given to the colour with the most good blocks left each time."""
    d = dict.fromkeys(COLOURS, 0)
    for _ in range(round(level * sum(counts.values()))):
        col = max(COLOURS, key=lambda x: (counts[x] - d[x], -COLOURS.index(x)))
        d[col] += 1
    return d


def design(seed_base: int = SEED_BASE, start_z: float | None = None) -> list[dict]:
    rows = []
    for ni, n in enumerate(PILE_SIZES):
        for m, mix in enumerate(MIXES):
            counts = colour_counts(n, mix, ni + m)
            level = DEFECT_LEVELS[(m + ni) % 3]
            sid = f"S{len(rows) + 1:02d}"
            rows.append({
                "id": sid,
                "pieces": n,
                "mix": mix,
                "counts": counts,
                "missing_screw": defect_counts(counts, level),
                "pile": PILE_NAMES[(m + ni) % 4],
                "look": LOOK_NAMES[(m + 3 * ni + m // 4) % 4],
                "defect_level": level,
                "jitter": JITTER_NAMES[(m // 2 + ni) % 2],
            })
    for r in rows:
        # Beige first: the generator breaks ties between colours in this order, and beige is the hardest to grasp.
        r["colors"] = [c for c in ("beige", "black", "blue") if r["counts"][c] > 0]
        r["clean_fraction"] = LOOKS[r["look"]]["clean"]
        r["seed"] = seed_base + 100 * int(r["id"][1:])
        if start_z is not None:
            r["start_z_m"] = start_z
        r["episodes"] = EPISODES_PER_SCENARIO
    return rows


def build_layout(base: dict, s: dict) -> dict:
    lay = copy.deepcopy(base)
    roster = {}
    for c in COLOURS:
        good = s["counts"][c] - s["missing_screw"][c]
        if good > 0:
            roster[VARIANT[c]] = good
        if s["missing_screw"][c] > 0:
            roster[VARIANT[c] + "_missing_screw"] = s["missing_screw"][c]
    lay["blocks"]["roster"] = roster

    lay.setdefault("jumble", {}).update(copy.deepcopy(PILES[s["pile"]]))

    look = LOOKS[s["look"]]
    f = look["light"]
    if f != 1.0:
        light = lay["lighting"]
        for key in ("dome", "rect", "distant"):
            light[f"{key}_intensity_range"] = [round(v * f, 1) for v in light[f"{key}_intensity_range"]]
            light[f"{key}_intensity_fixed"] = round(light[f"{key}_intensity_fixed"] * f, 1)
    lay.setdefault("clutter", {})["enabled"] = look["clutter"]
    if look["num_props"] is not None:
        lay["clutter"]["num_props"] = look["num_props"]

    if s["jitter"] == "wide":
        rnd = lay["randomization"]
        rnd["box_pos_jitter_m"] = {k: WIDE_JITTER["box_pos_m"] for k in rnd["box_pos_jitter_m"]}
        rnd["box_yaw_jitter_deg"] = {k: WIDE_JITTER["box_yaw_deg"] for k in rnd["box_yaw_jitter_deg"]}
        lay["start"]["xy_jitter_m"] = WIDE_JITTER["start_xy_m"]
        lay["start"]["z_jitter_m"] = WIDE_JITTER["start_z_m"]
        lay["start"]["yaw_jitter_rad"] = WIDE_JITTER["start_yaw_rad"]

    if "start_z_m" in s:
        lay["start"]["z_m"] = s["start_z_m"]  # fingertip height above the table at the episode start
    lay["_scenario"] = {k: s[k] for k in ("id", "pieces", "mix", "counts", "missing_screw", "pile", "look", "jitter")}
    return lay


def table(rows: list[dict]) -> str:
    def defects(r):
        return ", ".join(f"{v} {k}" for k, v in r["missing_screw"].items() if v) or "none"

    lines = ["| # | Pieces | Mix | Blue | Black | Beige | Missing screw | Pile | Look | Jitter |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c = r["counts"]
        lines.append(f"| {r['id']} | {r['pieces']} | {r['mix']} | {c['blue']} | {c['black']} | {c['beige']} | "
                     f"{defects(r)} | {r['pile']} | {r['look']} | {r['jitter']} |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", type=Path, default=REPO / "config" / "sim_layout.json", help="Base layout to copy.")
    ap.add_argument("--out", type=Path, default=REPO / "config" / "scenarios", help="Folder for the scenario files.")
    ap.add_argument("--print", action="store_true", help="Print the scenario table (markdown).")
    ap.add_argument("--start-z", type=float, default=None,
                    help="Start fingertip height above the table in m (default: the base layout's, 0.19).")
    ap.add_argument("--seed-base", type=int, default=SEED_BASE,
                    help="Seeds are seed-base + 100 x scenario number; use a new base for every new set.")
    args = ap.parse_args()

    base = json.loads(args.base.read_text())
    rows = design(args.seed_base, args.start_z)
    args.out.mkdir(parents=True, exist_ok=True)
    for s in rows:
        path = args.out / f"{s['id']}.json"
        path.write_text(json.dumps(build_layout(base, s), indent=2) + "\n")
        try:
            s["layout"] = str(path.relative_to(REPO))
        except ValueError:
            s["layout"] = str(path)
    manifest = {"base": str(args.base), "episodes_per_scenario": EPISODES_PER_SCENARIO, "scenarios": rows}
    (args.out / "scenarios.json").write_text(json.dumps(manifest, indent=2) + "\n")

    if args.print:
        print(table(rows))
        print()
    pieces = {c: sum(r["counts"][c] for r in rows) for c in COLOURS}
    print(f"Wrote {len(rows)} scenarios to {args.out} ({len(rows) * EPISODES_PER_SCENARIO} episodes planned).")
    print(f"Pieces per colour: {pieces}; missing screw: {sum(sum(r['missing_screw'].values()) for r in rows)}"
          f" of {sum(r['pieces'] for r in rows)}")
    for key in ("pile", "look", "jitter", "defect_level"):
        print(f"  {key}: {dict(Counter(r[key] for r in rows))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
