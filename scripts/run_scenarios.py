#!/usr/bin/env python3
"""Run the sim scenario grid (config/scenarios/scenarios.json) on N parallel workers.

Each worker runs one generator process at a time (scripts/sim_ur3_kitting.py, unchanged) with the scenario's layout,
colours, clean fraction and seed, and writes it to <out>/<scenario id>/. Jobs are interleaved across pile sizes and
colour mixes, so a partial run is still balanced. Re-running the same command skips scenarios that already reached
their episode count (resume); an unfinished scenario folder is moved to <out>/_incomplete/ and run again.

  python3 scripts/run_scenarios.py --out sim_data/scen_v1                     # all 60 scenarios, 2 workers
  python3 scripts/run_scenarios.py --out sim_data/scen_test --only S03,S08 --episodes 2
  python3 scripts/run_scenarios.py --out sim_data/scen_v1 --dry-run           # print the commands only

Start it detached so it survives a closed terminal or VS Code window:
  nohup python3 scripts/run_scenarios.py --out sim_data/scen_v1 > /tmp/scen_v1.log 2>&1 &
Stop it with: kill <runner pid> (its generator processes are stopped too).
Outputs: <out>/_logs/<id>.log (generator output), <out>/summary.jsonl (one line per job), <out>/summary.json (totals).
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GENERATOR = REPO / "scripts" / "sim_ur3_kitting.py"
ISAACLAB_DIR = Path("/workspace/isaaclab")

STOP = threading.Event()
RUNNING: dict[str, subprocess.Popen] = {}
LOCK = threading.Lock()


def log(msg: str) -> None:
    with LOCK:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", type=Path, default=REPO / "config" / "scenarios" / "scenarios.json")
    ap.add_argument("--out", type=Path, required=True, help="Batch folder, e.g. sim_data/scen_v1")
    ap.add_argument("--workers", type=int, default=2, help="Generator processes in parallel (2 fit one L40S).")
    ap.add_argument("--only", default="", help="Comma-separated scenario ids, run in this order (e.g. S03,S08).")
    ap.add_argument("--episodes", type=int, default=0, help="Episodes per scenario (default: the manifest's).")
    ap.add_argument("--max-attempts-factor", type=float, default=12.0, help="Passed to the generator.")
    ap.add_argument("--timeout-min", type=float, default=25.0, help="Kill a scenario run after this many minutes.")
    ap.add_argument("--stagger-s", type=float, default=30.0, help="Delay between the workers' first starts.")
    ap.add_argument("--force", action="store_true", help="Re-run scenarios that are already complete.")
    ap.add_argument("--dry-run", action="store_true", help="Print the commands, run nothing.")
    args = ap.parse_args()
    if not args.out.is_absolute():
        args.out = (REPO / args.out).resolve()
    if not args.manifest.is_absolute():
        args.manifest = (REPO / args.manifest).resolve()
    return args


def interleaved(scenarios: list[dict]) -> list[dict]:
    """S01..S60 are grouped by pile size; run them colour mix by colour mix across all pile sizes instead."""
    def key(s):
        idx = int(s["id"][1:]) - 1
        return (idx % 10, idx // 10)
    return sorted(scenarios, key=key)


def accepted(out_dir: Path) -> int:
    rep = out_dir / "generation_report.json"
    if rep.is_file():
        try:
            return int(json.loads(rep.read_text()).get("accepted", 0))
        except (ValueError, OSError):
            pass
    return sum(1 for p in out_dir.glob("ep_*/meta.json"))


def command(s: dict, args: argparse.Namespace, out_dir: Path, episodes: int) -> list[str]:
    layout = Path(s["layout"])
    if not layout.is_absolute():
        layout = REPO / layout
    return [
        "uv", "run", "isaaclab", "-p", str(GENERATOR),
        "--layout", str(layout),
        "--num-episodes", str(episodes),
        "--seed", str(s["seed"]),
        "--out", str(out_dir),
        "--colors", *s["colors"],
        "--clean-fraction", str(s["clean_fraction"]),
        "--max-attempts-factor", str(args.max_attempts_factor),
    ]


def run_one(s: dict, args: argparse.Namespace) -> dict:
    sid = s["id"]
    out_dir = args.out / sid
    episodes = args.episodes or int(s["episodes"])
    result = {"id": sid, "target": episodes, "pieces": s["pieces"], "mix": s["mix"], "pile": s["pile"],
              "look": s["look"], "jitter": s["jitter"]}

    if out_dir.exists() and not args.force and accepted(out_dir) >= episodes:
        return {**result, "status": "skipped (already complete)", "accepted": accepted(out_dir), "rc": 0, "seconds": 0}
    if out_dir.exists():
        dest = args.out / "_incomplete" / f"{sid}-{time.strftime('%H%M%S')}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(out_dir), str(dest))

    cmd = command(s, args, out_dir, episodes)
    if args.dry_run:
        print("cd", ISAACLAB_DIR, "&&", " ".join(cmd))
        return {**result, "status": "dry-run", "accepted": 0, "rc": 0, "seconds": 0}

    log_path = args.out / "_logs" / f"{sid}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    t0 = time.time()
    with open(log_path, "w") as fh:
        fh.write("$ cd " + str(ISAACLAB_DIR) + " && " + " ".join(cmd) + "\n")
        fh.flush()
        proc = subprocess.Popen(cmd, cwd=ISAACLAB_DIR, stdout=fh, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)
        with LOCK:
            RUNNING[sid] = proc
        try:
            rc = proc.wait(timeout=args.timeout_min * 60)
            status = "ok" if rc == 0 else "short" if rc == 1 else f"failed (rc {rc})"
        except subprocess.TimeoutExpired:
            _kill(proc)
            rc, status = -9, f"timeout after {args.timeout_min:.0f} min"
        finally:
            with LOCK:
                RUNNING.pop(sid, None)
    if STOP.is_set():
        status = "stopped"

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scenario.json").write_text(json.dumps(s, indent=2) + "\n")
    layout = Path(s["layout"]) if Path(s["layout"]).is_absolute() else REPO / s["layout"]
    if layout.is_file():
        shutil.copyfile(layout, out_dir / "layout.json")  # the exact scene settings this folder was generated with
    report = {}
    rep = out_dir / "generation_report.json"
    if rep.is_file():
        try:
            report = json.loads(rep.read_text())
        except ValueError:
            pass
    return {**result, "status": status, "rc": rc, "accepted": accepted(out_dir), "seconds": round(time.time() - t0),
            "attempts": report.get("attempts"), "by_colour": report.get("accepted_by_color", {})}


def _kill(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def worker(i: int, jobs: queue.Queue, args: argparse.Namespace, results: list, total: int) -> None:
    if i and not args.dry_run:
        STOP.wait(i * args.stagger_s)
    while not STOP.is_set():
        try:
            s = jobs.get_nowait()
        except queue.Empty:
            return
        if not args.dry_run:
            log(f"worker {i}: start {s['id']} ({s['pieces']} pieces, {s['mix']}, {s['pile']}, {s['look']}, {s['jitter']})")
        r = run_one(s, args)
        with LOCK:
            results.append(r)
            n = len(results)
            if not args.dry_run:
                with open(args.out / "summary.jsonl", "a") as fh:
                    fh.write(json.dumps(r) + "\n")
        if not args.dry_run:
            log(f"[{n}/{total}] {r['id']}: {r['status']}, {r['accepted']}/{r['target']} episodes, {r['seconds']} s, "
                f"attempts {r.get('attempts')}, colours {r.get('by_colour', {})}")


def totals(args: argparse.Namespace, scenarios: list[dict]) -> dict:
    """Count every episode in the batch folder by asked colour and by each scenario factor."""
    by = {k: Counter() for k in ("colour", "pieces", "mix_family", "pile", "look", "jitter", "visual_dr")}
    per_scenario = {}
    for s in scenarios:
        n = 0
        for meta_path in sorted((args.out / s["id"]).glob("ep_*/meta.json")):
            try:
                meta = json.loads(meta_path.read_text())
            except ValueError:
                continue
            n += 1
            by["colour"][meta.get("target_color", "?")] += 1
            by["visual_dr"][meta.get("visual_dr", "?")] += 1
            by["pieces"][str(s["pieces"])] += 1
            by["mix_family"][s["mix"].split("-")[0]] += 1
            for k in ("pile", "look", "jitter"):
                by[k][s[k]] += 1
        per_scenario[s["id"]] = n
    return {"episodes": sum(per_scenario.values()), "by": {k: dict(v) for k, v in by.items()},
            "per_scenario": per_scenario}


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text())
    scenarios = manifest["scenarios"]
    if args.only:
        wanted = [x.strip() for x in args.only.split(",") if x.strip()]
        by_id = {s["id"]: s for s in scenarios}
        missing = [x for x in wanted if x not in by_id]
        if missing:
            sys.exit(f"Unknown scenario id(s): {missing}")
        scenarios = [by_id[x] for x in wanted]
    else:
        scenarios = interleaved(scenarios)
    if not args.dry_run and shutil.which("uv") is None:
        sys.exit("uv not found on PATH: run this inside the Brev vscode container (bash -l).")
    args.out.mkdir(parents=True, exist_ok=True)

    def on_signal(signum, _frame):
        log(f"signal {signum}: stopping workers and their generator processes")
        STOP.set()
        with LOCK:
            procs = list(RUNNING.values())
        for p in procs:
            _kill(p)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    jobs: queue.Queue = queue.Queue()
    for s in scenarios:
        jobs.put(s)
    log(f"batch {args.out}: {len(scenarios)} scenario(s), {args.workers} worker(s), "
        f"{args.episodes or 'manifest'} episodes each; runner pid {os.getpid()}")
    t0 = time.time()
    results: list[dict] = []
    threads = [threading.Thread(target=worker, args=(i, jobs, args, results, len(scenarios)), daemon=True)
               for i in range(max(1, args.workers))]
    for t in threads:
        t.start()
    for t in threads:
        while t.is_alive():
            t.join(timeout=1.0)
    if args.dry_run:
        return 0

    summary = {
        "out": str(args.out),
        "minutes": round((time.time() - t0) / 60, 1),
        "scenarios": len(scenarios),
        "status": dict(Counter(r["status"] for r in results)),
        "not_complete": [r["id"] for r in results if r["accepted"] < r["target"]],
        **totals(args, scenarios),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log(f"done in {summary['minutes']} min: {summary['episodes']} episodes; status {summary['status']}; "
        f"by colour {summary['by']['colour']}; not complete {summary['not_complete']}")
    return 0 if not summary["not_complete"] and not STOP.is_set() else 1


if __name__ == "__main__":
    raise SystemExit(main())
