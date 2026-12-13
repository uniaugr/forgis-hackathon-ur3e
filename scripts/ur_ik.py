"""UR3 (CB3) inverse kinematics and Cartesian path planning for the kitting pipeline. numpy only, no robot needed.

Closed form (Hawkins, "Analytic inverse kinematics for the Universal Robots UR-5/UR-10 arms"), using the same DH
parameters as `ur_kinematics.flange`, so `flange(ik(T)) == T` is the contract (tests/test_ur_ik.py checks it
on thousands of random poses). Up to 8 joint solutions exist for one pose; `select_solution` picks the one closest
to where the arm is now, within the joint limits, so a path never flips elbow / wrist branch by accident.

Frames: base frame of `cell.state()["tcp_pose"]` = [x, y, z, qx, qy, qz, qw]. The flange -> TCP transform is the
tool offset fitted by `ur_kinematics.tool_offset` from one live (q, tcp_pose) sample, or built with `tool_z_offset`.

The planners return plain lists of joint vectors. They never talk to the arm: the caller (kitting_pipeline.Arm)
checks them against the workspace box, the table and the joint limits, then runs them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

import ur_kinematics as kin

D1, D4, D5, D6 = kin.D[0], kin.D[3], kin.D[4], kin.D[5]
A2, A3 = kin.A[1], kin.A[2]
TWO_PI = 2.0 * math.pi
# UR3 CB3 joint limits are +-360 deg on every joint; use the cell's capabilities() when you have them.
UR3_JOINT_MIN = np.full(6, -TWO_PI)
UR3_JOINT_MAX = np.full(6, TWO_PI)


class IKError(RuntimeError):
    """No acceptable joint solution (unreachable pose, joint limits, or a branch flip along a path)."""


# ----------------------------------------------------------------------------- small helpers
def wrap_pi(a):
    return (np.asarray(a, dtype=float) + math.pi) % TWO_PI - math.pi


def tool_z_offset(length_m: float) -> np.ndarray:
    """Flange -> TCP for a tool whose tip is `length_m` along the flange's z axis."""
    T = np.eye(4)
    T[2, 3] = length_m
    return T


def rotvec_to_R(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    k = v / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def R_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion [x, y, z, w] with w >= 0 (the cell's pose convention)."""
    t = np.trace(R)
    if t > 0:
        s = 2.0 * math.sqrt(t + 1.0)
        q = np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s])
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = np.zeros(4)
        q[i] = 0.25 * s
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
        q[3] = (R[k, j] - R[j, k]) / s
    return q if q[3] >= 0 else -q


def T_to_pose(T: np.ndarray) -> list[float]:
    """4x4 -> [x, y, z, qx, qy, qz, qw], the pose format of cell.move_l / state()."""
    return [*map(float, T[:3, 3]), *map(float, R_to_quat_xyzw(T[:3, :3]))]


def tool_down_R(yaw: float) -> np.ndarray:
    """Tool z pointing straight down, rotated by `yaw` about the vertical (tool x = heading)."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])


def tool_down_T(xyz: Sequence[float], yaw: float = 0.0) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = tool_down_R(yaw)
    T[:3, 3] = xyz
    return T


def tool_yaw(T: np.ndarray) -> float:
    """Heading of a tool-down pose (inverse of tool_down_R for a pose that is pointing down)."""
    return math.atan2(T[1, 0], T[0, 0])


# ----------------------------------------------------------------------------- inverse kinematics
def ik_flange(T06: np.ndarray, tol: float = 1e-6) -> list[np.ndarray]:
    """All joint solutions (0..8) that put the flange at T06 (4x4, base frame). Each is verified with forward kinematics."""
    T06 = np.asarray(T06, dtype=float)
    sols: list[np.ndarray] = []
    P05 = (T06 @ np.array([0.0, 0.0, -D6, 1.0]))[:3]
    R = math.hypot(P05[0], P05[1])
    if R < abs(D4) - 1e-9:
        return sols
    psi, phi = math.atan2(P05[1], P05[0]), math.acos(float(np.clip(D4 / R, -1.0, 1.0)))
    T60 = np.linalg.inv(T06)
    for th1 in (psi + phi + math.pi / 2, psi - phi + math.pi / 2):
        s1, c1 = math.sin(th1), math.cos(th1)
        c5 = (T06[0, 3] * s1 - T06[1, 3] * c1 - D4) / D6
        if abs(c5) > 1.0 + 1e-9:
            continue
        for sign5 in (1.0, -1.0):
            th5 = sign5 * math.acos(float(np.clip(c5, -1.0, 1.0)))
            s5 = math.sin(th5)
            if abs(s5) < 1e-6:  # wrist singularity: joints 4 and 6 line up, only their sum matters; keep th6 = 0
                th6 = 0.0
            else:
                th6 = math.atan2(
                    (-T60[1, 0] * s1 + T60[1, 1] * c1) / s5,
                    (T60[0, 0] * s1 - T60[0, 1] * c1) / s5,
                )
            T01 = kin._dh(th1, kin.D[0], kin.A[0], kin.ALPHA[0])
            T45 = kin._dh(th5, kin.D[4], kin.A[4], kin.ALPHA[4])
            T56 = kin._dh(th6, kin.D[5], kin.A[5], kin.ALPHA[5])
            T14 = np.linalg.inv(T01) @ T06 @ np.linalg.inv(T45 @ T56)
            P13 = (T14 @ np.array([0.0, -D4, 0.0, 1.0]))[:3]
            L = float(np.linalg.norm(P13))
            if L < 1e-9:
                continue
            c3 = (L * L - A2 * A2 - A3 * A3) / (2.0 * A2 * A3)
            if abs(c3) > 1.0 + 1e-9:
                continue
            for sign3 in (1.0, -1.0):
                th3 = sign3 * math.acos(float(np.clip(c3, -1.0, 1.0)))
                th2 = -math.atan2(P13[1], -P13[0]) + math.asin(float(np.clip(A3 * math.sin(th3) / L, -1.0, 1.0)))
                T12 = kin._dh(th2, kin.D[1], kin.A[1], kin.ALPHA[1])
                T23 = kin._dh(th3, kin.D[2], kin.A[2], kin.ALPHA[2])
                T34 = np.linalg.inv(T12 @ T23) @ T14
                th4 = math.atan2(T34[1, 0], T34[0, 0])
                q = wrap_pi([th1, th2, th3, th4, th5, th6])
                if np.max(np.abs(kin.flange(q) - T06)) < tol:
                    sols.append(q)
    return sols


def ik_tcp(T_tcp: np.ndarray, offset: np.ndarray) -> list[np.ndarray]:
    """All joint solutions for a TCP pose (4x4 in the base frame) given the flange -> TCP `offset` (4x4)."""
    return ik_flange(np.asarray(T_tcp, dtype=float) @ np.linalg.inv(offset))


def _nearest_equivalent(q: np.ndarray, seed: np.ndarray, jmin: np.ndarray, jmax: np.ndarray) -> np.ndarray | None:
    """Each joint is only defined modulo 2 pi: take the representative closest to the seed that is within limits."""
    out = np.empty(6)
    for i in range(6):
        best = None
        for k in (-2, -1, 0, 1, 2):
            cand = q[i] + k * TWO_PI
            if jmin[i] <= cand <= jmax[i] and (best is None or abs(cand - seed[i]) < abs(best - seed[i])):
                best = cand
        if best is None:
            return None
        out[i] = best
    return out


def select_solution(
    sols: Sequence[np.ndarray],
    q_seed,
    jmin=UR3_JOINT_MIN,
    jmax=UR3_JOINT_MAX,
    margin: float = 0.02,
    weights=(3.0, 3.0, 2.0, 1.0, 1.0, 0.5),
) -> np.ndarray | None:
    """The solution nearest the seed (weighted: moving the big joints costs more), inside the joint limits."""
    q_seed = np.asarray(q_seed, dtype=float)
    lo, hi = np.asarray(jmin) + margin, np.asarray(jmax) - margin
    w = np.asarray(weights, dtype=float)
    best, best_cost = None, math.inf
    for q in sols:
        q = _nearest_equivalent(np.asarray(q), q_seed, lo, hi)
        if q is None:
            continue
        cost = float(np.sum(w * (q - q_seed) ** 2))
        if cost < best_cost:
            best, best_cost = q, cost
    return best


def solve(T_tcp, offset, q_seed, jmin=UR3_JOINT_MIN, jmax=UR3_JOINT_MAX, margin: float = 0.02) -> np.ndarray:
    """One joint vector (nearest to q_seed, within limits) for a TCP pose, or IKError."""
    sols = ik_tcp(T_tcp, offset)
    q = select_solution(sols, q_seed, jmin, jmax, margin)
    if q is None:
        p = np.asarray(T_tcp)[:3, 3]
        if not sols:
            raise IKError(f"no joint solution (kinematically unreachable) for the tool at {np.round(p, 3).tolist()}")
        lo, hi = np.asarray(jmin, dtype=float) + margin, np.asarray(jmax, dtype=float) - margin
        seed = np.asarray(q_seed, dtype=float)
        best_viol = None
        for cand in sols:
            viol = []
            for j in range(6):
                vals = [cand[j] + k * TWO_PI for k in (-2, -1, 0, 1, 2)]
                if not any(lo[j] <= v <= hi[j] for v in vals):
                    nearest = min(vals, key=lambda v: abs(v - seed[j]))
                    viol.append(f"j{j + 1}={nearest:.2f} not in [{lo[j]:.2f},{hi[j]:.2f}]")
            if best_viol is None or len(viol) < len(best_viol):
                best_viol = viol
        detail = "; ".join(best_viol or [])
        raise IKError(
            f"no joint solution within limits for the tool at {np.round(p, 3).tolist()} "
            f"({len(sols)} kinematic solutions, closest violates {detail})"
        )
    return q


# ----------------------------------------------------------------------------- Cartesian paths
def interpolate_pose(T0: np.ndarray, T1: np.ndarray, s: float) -> np.ndarray:
    """Straight line in position, geodesic in orientation; s in [0, 1]."""
    T = np.eye(4)
    T[:3, 3] = (1 - s) * T0[:3, 3] + s * T1[:3, 3]
    T[:3, :3] = T0[:3, :3] @ rotvec_to_R(s * kin.rotvec(T0[:3, :3].T @ T1[:3, :3]))
    return T


def plan_line(
    q_start,
    T_goal: np.ndarray,
    offset: np.ndarray,
    jmin=UR3_JOINT_MIN,
    jmax=UR3_JOINT_MAX,
    step_m: float = 0.01,
    step_rad: float = 0.05,
    max_joint_jump: float = 0.3,
) -> list[np.ndarray]:
    """Joint path (list of vectors, first = q_start) along the straight tool line from the current pose to T_goal.

    Each pose gets the IK solution nearest the previous one. A jump of any joint above `max_joint_jump` between two
    neighbouring samples means the line crosses a singularity or an elbow / wrist flip: IKError, never a wild move.
    """
    q0 = np.asarray(q_start, dtype=float)
    T0 = kin.tcp(q0, offset)
    dist = float(np.linalg.norm(T_goal[:3, 3] - T0[:3, 3]))
    turn = float(np.linalg.norm(kin.rotvec(T0[:3, :3].T @ T_goal[:3, :3])))
    n = max(1, math.ceil(max(dist / step_m, turn / step_rad)))
    path = [q0]
    for i in range(1, n + 1):
        T = interpolate_pose(T0, T_goal, i / n)
        q = select_solution(ik_tcp(T, offset), path[-1], jmin, jmax)
        if q is None:
            raise IKError(f"line leaves the reachable workspace at {i}/{n}: tool {np.round(T[:3, 3], 3).tolist()}")
        if np.max(np.abs(q - path[-1])) > max_joint_jump:
            raise IKError(
                f"line needs a {np.degrees(np.max(np.abs(q - path[-1]))):.0f} deg joint jump at {i}/{n} "
                f"(near a singularity or a branch flip); route it with a joint move instead"
            )
        path.append(q)
    return path


def path_duration(path: Sequence[np.ndarray], max_speed: float, min_dt: float = 0.02) -> list[float]:
    """Cumulative times (s) so that no joint moves faster than max_speed rad/s; times[0] = 0."""
    t = [0.0]
    for a, b in zip(path[:-1], path[1:]):
        t.append(t[-1] + max(min_dt, float(np.max(np.abs(np.asarray(b) - np.asarray(a)))) / max_speed))
    return t


def sample_path_cartesian(path: Sequence[np.ndarray], offset: np.ndarray) -> np.ndarray:
    """Tool positions (N, 3) along a joint path, for safety checks (workspace box, table height)."""
    return np.array([kin.tcp(q, offset)[:3, 3] for q in path])
