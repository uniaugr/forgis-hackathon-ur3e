#!/usr/bin/env python3
"""Read-only live monitor of the arm: mode, tool position, joint angles. Sends nothing, moves nothing.

Run it in a second terminal while you guide the arm in freedrive: when the arm stops going lower, the last lines show
the mode (freedrive / protective_stop / ...), the tool height and which joint is where. A change of mode is printed
on its own line.

    uv run --env-file .env python scripts/watch_state.py
"""

import math
import os
import shutil
import sys
import time

from cell_api import Cell, CellError


def main() -> int:
    host, token = os.environ.get("CELL_HOST"), os.environ.get("CELL_TOKEN")
    if not host or not token:
        print("set CELL_HOST and CELL_TOKEN (uv run --env-file .env ...)", file=sys.stderr)
        return 2
    cell = Cell(host, token, timeout_s=5.0)
    lo = [math.degrees(v) for v in cell.capabilities()["joint_min"]]
    hi = [math.degrees(v) for v in cell.capabilities()["joint_max"]]
    last_mode = None
    last_near: list[str] = []
    z_min = math.inf
    lowest_snapshot: tuple[tuple[float, float, float], list[int], str] | None = None
    try:
        while True:
            st = cell.state()
            x, y, z = st["tcp_pose"][:3]
            deg = [math.degrees(v) for v in st["position"]]
            rdeg = [round(d) for d in deg]
            if z < z_min:
                z_min = z
                lowest_snapshot = ((x, y, z), rdeg, st["mode"])
            near = [f"j{i + 1}={d:.0f}" for i, (d, a, b) in enumerate(zip(deg, lo, hi)) if min(d - a, b - d) < 5]
            if st["mode"] != last_mode:
                print(f"\n>>> mode is now {st['mode']}")
                last_mode = st["mode"]
            if near != last_near:
                if near:
                    print(f"\n>>> NEAR JOINT LIMIT: {', '.join(near)}")
                last_near = near
            jstr = ",".join(str(d) for d in rdeg)
            line = f"{st['mode']} x{x:+.3f} y{y:+.3f} z{z:+.3f} min{z_min:+.3f} j[{jstr}]"
            width = max(40, shutil.get_terminal_size((80, 24)).columns - 1)
            sys.stdout.write("\r" + line[:width].ljust(width))
            sys.stdout.flush()
            time.sleep(0.2)
    except KeyboardInterrupt:
        print()
        if lowest_snapshot is not None:
            (lx, ly, lz), lj, lmode = lowest_snapshot
            print(f"Lowest z: {lz:+.3f} m at x={lx:+.3f} y={ly:+.3f} (mode={lmode}, joints={lj})")
    except CellError as e:
        print(f"\n{e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
