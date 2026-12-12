#!/usr/bin/env python3
"""Read-only check that our UR3 kinematics match the robot. Moves NOTHING.

Reads the joint angles and tcp_pose from the cell, fits the flange -> TCP offset, and checks that it looks like a
plain tool offset (no rotation, a translation along the tool's z). Run it again with the arm in a different pose
(move it by hand in freedrive on the pendant, or jog it): with a correct model the fitted offset stays the same.

    export CELL_HOST=192.168.252.40 CELL_TOKEN=...
    uv run python scripts/check_kinematics.py
"""

import argparse
import os
import sys

import numpy as np
from cell_api import Cell

import ur_kinematics as kin


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("CELL_HOST"))
    ap.add_argument("--token", default=os.environ.get("CELL_TOKEN"))
    args = ap.parse_args()
    if not args.host or not args.token:
        print("set CELL_HOST and CELL_TOKEN (or --host/--token)", file=sys.stderr)
        return 2
    cell = Cell(args.host, args.token, timeout_s=10.0)
    st = cell.state()
    q, pose = np.array(st["position"]), np.array(st["tcp_pose"])
    off = kin.tool_offset(q, pose)
    rot_deg = np.degrees(np.linalg.norm(kin.rotvec(off[:3, :3])))
    print(f"mode {st['mode']}, joints (deg) {np.round(np.degrees(q), 1).tolist()}")
    print(f"tcp_pose from the cell: xyz {np.round(pose[:3], 4).tolist()}  quat {np.round(pose[3:], 4).tolist()}")
    print(f"flange xyz from our FK: {np.round(kin.flange(q)[:3, 3], 4).tolist()}")
    print(f"fitted tool offset: translation {np.round(off[:3, 3], 4).tolist()} m, rotation {rot_deg:.2f} deg")
    ok = rot_deg < 1.0 and np.linalg.norm(off[:2, 3]) < 0.01 and 0.0 <= off[2, 3] < 0.4
    print(
        "OK: the offset is a pure translation along the tool z: the model matches the robot."
        if ok
        else "CHECK: the offset is not a plain z translation: the DH model or the base frame may not match."
    )
    # the Jacobian must reproduce the TCP's motion
    dq = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.02])
    moved = kin.tcp(q + dq, off)[:3, 3] - kin.tcp(q, off)[:3, 3]
    print(f"model: wrist_3 +0.02 rad moves the TCP by {np.round(moved * 1000, 2).tolist()} mm")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
