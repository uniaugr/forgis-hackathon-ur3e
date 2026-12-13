"""Preview or step through the round trip from Grasp Clear via Grasp Home to Inspection A."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from cell_api import Cell, CellError

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from utils import ur_ik as ik, ur_kinematics as kin
from utils.cell_config import DEFAULT_HOST, read_cell_token
from utils.groot_picker import MIN_TOOL_Z, joints
from utils.motion_primitives import GRASP_CLEAR_JOINTS, GRASP_CLEAR_POSE, GRASP_HOME_POSE, HOME_JOINTS

STATIONS = ROOT / "config" / "stations.json"
MOVE_J_SPEED = 0.2  # rad/s
JOINT_NAMES = ik.JOINT_NAMES


def verify_tcp(name, expected, actual):
    distance = np.linalg.norm(actual[:3, 3] - expected[:3, 3])
    angle = np.degrees(np.linalg.norm(kin.rotvec(expected[:3, :3].T @ actual[:3, :3])))
    if not (distance <= .005 and angle <= 2):
        raise RuntimeError(f"{name}: TCP mismatch {distance*1000:.2f} mm, {angle:.2f} deg "
                           "(limits 5 mm, 2 deg). Check the active TCP and robot model.")
    return distance, angle


def tool_model():
    # UR3_1 tool.yaml, documented in joseph/pipeline-shell docs/gripper.md.
    # Fitting the tool to a single pose also fits the nominal arm model's error there.
    offset = np.eye(4)
    offset[2, 3] = .176
    return offset


def checked_offset(start, pose):
    offset = tool_model()
    distance, angle = verify_tcp("Start", kin.tcp(start, offset), kin.pose_to_T(pose))
    print(f"176 mm tool model at start: {distance*1000:.2f} mm, {angle:.2f} deg residual")
    return offset


def check_tool_height(xyz):
    if np.shape(xyz) != (3,) or not np.isfinite(xyz).all():
        raise ValueError("Invalid TCP position")
    if xyz[2] < MIN_TOOL_Z:
        raise RuntimeError(f"TCP height {xyz[2]:.4f} m below minimum {MIN_TOOL_Z} m")


# Sampled proximity screen only. Camera optical center from cam1 calibration
# 20261213-123405-248662, plus estimated rear housing and outer bracket points.
# 100 mm is a planning threshold to link axes, not measured surface clearance.
MIN_CAMERA_AXIS_DISTANCE = .100
CAMERA_POINTS = np.array([[.06905, .00321, .03609], [.07219, .00312, .01634],
                          [.085, 0., -.008]])


def camera_axis_distance(q):
    """Minimum distance to the nominal upper arm, forearm and Wrist 1 axes."""
    transform = np.eye(4)
    origins = []
    for i, angle in enumerate(q):
        transform = transform @ kin._dh(angle, kin.D[i], kin.A[i], kin.ALPHA[i])
        origins.append(transform[:3, 3])
    points = CAMERA_POINTS @ transform[:3, :3].T + transform[:3, 3]
    axes = np.diff(origins[:4], axis=0)
    relative = points[:, None, :] - np.array(origins[:3])
    fraction = np.sum(relative * axes, axis=2) / np.sum(axes * axes, axis=1)
    nearest = relative - np.clip(fraction, 0, 1)[:, :, None] * axes
    return float(np.min(np.linalg.norm(nearest, axis=2)))


def check_segment(start, end, offset):
    count = max(2, int(np.ceil(np.max(np.abs(end - start)) / .01)) + 1)
    minimum = np.inf
    for q in np.linspace(start, end, count):
        check_tool_height(kin.tcp(q, offset)[:3, 3])
        distance = camera_axis_distance(q)
        if not distance >= MIN_CAMERA_AXIS_DISTANCE:
            raise RuntimeError(f"Wrist camera too close to an arm axis in the model ({distance*1000:.1f} mm)")
        minimum = min(minimum, distance)
    return minimum


def plan(stations, start, offset, low, high, bin_only=False, *, skip_inspection=False):
    def taught(name, q, seed):
        return ik.taught_target(name, q, seed, low, high)

    clear = taught("start -> grasp_clear", GRASP_CLEAR_JOINTS, start)
    above = ik.solve(kin.pose_to_T(GRASP_HOME_POSE), offset, clear, low, high)
    route = [("grasp_clear", clear, MOVE_J_SPEED), ("grasp_home", above, MOVE_J_SPEED)]
    if not bin_only and not skip_inspection:
        previous, seed, _ = route[-1]
        if "inspect_joints" in stations:
            inspect = taught(f"{previous} -> inspect_pose", stations["inspect_joints"], seed)
        else:
            goal = kin.pose_to_T(stations["inspect_xyz"] + stations["inspect_quat"])
            candidates = []
            for solution in ik.ik_tcp(goal, offset):
                q = ik.select_solution([solution], seed, low, high)
                if q is None or np.max(np.abs(q - seed)) > np.pi:
                    continue
                try:
                    check_segment(seed, q, offset)
                except RuntimeError:
                    continue
                candidates.append(q)
            # Keep the nearest solution for diagnostic output if all paths are blocked.
            try:
                inspect = (min(candidates, key=lambda q: np.linalg.norm(q - seed)) if candidates
                           else ik.solve(goal, offset, seed, low, high))
            except ik.IKError as exc:
                raise ik.IKError(f"Inspection blocked before any move: {exc}. "
                                 "Use --check --skip-inspection to preview the two bin moves.") from exc
        route.append(("inspect_pose", inspect, MOVE_J_SPEED))
        if stations.get("return_to_grasp_clear"):
            # Reuse outbound targets so continuous joints unwind on the same branch.
            route.extend(route[-2::-1])
    return route


def report(route, start, offset):
    errors = []
    previous = "start"
    for index, (name, target, speed) in enumerate(route, 1):
        xyz = kin.tcp(target, offset)[:3, 3]
        print(f"{index}. MoveJ {name} at {speed:g} rad/s | TCP {xyz.round(4)} m | q {target.round(4)}")
        if name == "grasp_clear":
            expected = kin.pose_to_T(GRASP_CLEAR_POSE)
            actual = kin.tcp(target, offset)
            try:
                verify_tcp(name, expected, actual)
            except RuntimeError as exc:
                errors.append(str(exc))
        if np.max(np.abs(target - start)) > np.pi:
            errors.append(f"{name}: more than a half turn on one joint")
        try:
            check_tool_height(xyz)
            distance = check_segment(start, target, offset)
            print(f"   Minimum modeled camera-to-arm axis distance: {distance*1000:.0f} mm")
        except RuntimeError as exc:
            errors.append(f"{previous} -> {name}: {exc}")
        previous = name
        start = target
    if errors:
        raise RuntimeError("Preflight blocked before any move.\n" + "\n".join(errors))


def stationary(cell):
    state = cell.state()
    if state["mode"] != "ready" or state["moving"] is not False:
        raise RuntimeError("Arm must be ready and stationary")
    return joints(state), state["tcp_pose"]


def execute(cell, route, start, offset):
    report(route, start, offset)
    print("Check arm, cable and bin clearance for each move. Keep someone at the emergency stop.")
    for name, target, speed in route:
        if input(f"MoveJ to {name}? Type go, anything else stops: ").strip() != "go":
            return
        current, pose = stationary(cell)
        if np.max(np.abs(current - start)) > 0.01:
            raise RuntimeError("Arm changed since preflight")
        check_tool_height(pose[:3])
        check_segment(current, target, offset)
        try:
            print(cell.move_j(target.tolist(), speed=speed))
        except KeyboardInterrupt:
            print(cell.stop())
            raise
        current, pose = stationary(cell)
        check_tool_height(pose[:3])
        if np.max(np.abs(current - target)) > 0.01:
            raise RuntimeError(f"{name} joint verification failed")
        expected = kin.tcp(target, offset)
        actual = kin.pose_to_T(pose)
        verify_tcp(name, expected, actual)
        if name == "grasp_clear":
            verify_tcp("Measured grasp_clear", kin.pose_to_T(GRASP_CLEAR_POSE), actual)
        start = current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.getenv("CELL_HOST", DEFAULT_HOST))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Read live pose and joint limits, then preview only")
    mode.add_argument("--execute", action="store_true", help="Connect and confirm each real MoveJ")
    parser.add_argument("--skip-inspection", "--bin-only", action="store_true",
                        help="Only Grasp Clear and Grasp Home")
    args = parser.parse_args()
    stations = json.loads(STATIONS.read_text())
    if not args.skip_inspection:
        print("Inspection A: large base sweep in both directions. Check overhead and arm clearance.")
    if args.execute or args.check:
        if args.execute and not sys.stdin.isatty():
            parser.error("Execution requires an interactive terminal")
        cell = Cell(args.host, read_cell_token())
        caps = cell.capabilities()
        if caps["joint_names"] != JOINT_NAMES or "move_j" not in caps["commands"]:
            raise RuntimeError("Expected UR3 joint order and MoveJ support")
        if cell.jog_status()["on"] or cell.record_status()["recorder"]["recording"]:
            raise RuntimeError("End jogging and recording first")
        start, pose = stationary(cell)
        offset = checked_offset(start, pose)
        low, high = np.asarray(caps["joint_min"]), np.asarray(caps["joint_max"])
    else:
        print("Offline preview from saved Home with nominal joint limits. Home is not commanded.")
        start = np.array(HOME_JOINTS)
        offset = tool_model()
        low, high = ik.UR3_JOINT_MIN, ik.UR3_JOINT_MAX
    route = plan(stations, start, offset, low, high, skip_inspection=args.skip_inspection)
    if args.execute:
        execute(cell, route, start, offset)
    else:
        report(route, start, offset)


if __name__ == "__main__":
    try:
        main()
    except (CellError, RuntimeError, ValueError, OSError, KeyError) as exc:
        sys.exit(str(exc))
    except (EOFError, KeyboardInterrupt):
        sys.exit(130)
