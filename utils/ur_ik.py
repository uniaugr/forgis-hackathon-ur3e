"""UR3 analytic IK from joseph/pipeline-shell 5019583, scripts/ur_ik.py (Hawkins method)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from utils import ur_kinematics as kin

D1, D4, D5, D6 = kin.D[0], kin.D[3], kin.D[4], kin.D[5]
A2, A3 = kin.A[1], kin.A[2]
TWO_PI = 2.0 * math.pi
JOINT_NAMES = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
               "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
# Offline defaults only. Use the gateway limits for live planning.
UR3_JOINT_MIN = np.full(6, -TWO_PI)
UR3_JOINT_MAX = np.full(6, TWO_PI)


class IKError(RuntimeError):
    """No acceptable joint solution (unreachable pose, joint limits, or a branch flip along a path)."""


# ----------------------------------------------------------------------------- small helpers
def wrap_pi(a):
    return (np.asarray(a, dtype=float) + math.pi) % TWO_PI - math.pi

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


def nearest_angle(angle, reference, low, high):
    """Choose the closest whole-turn equivalent, preserving the raw reference turn count."""
    if not (math.isfinite(angle) and math.isfinite(reference) and low <= high):
        return None
    if low == math.inf or high == -math.inf:
        return None
    turns = round((reference - angle) / TWO_PI)
    if math.isfinite(low):
        turns = max(turns, math.ceil((low - angle) / TWO_PI))
    if math.isfinite(high):
        turns = min(turns, math.floor((high - angle) / TWO_PI))
    result = angle + TWO_PI * turns
    return result if low <= result <= high else None


def _nearest_equivalent(q, seed, jmin, jmax):
    values = [nearest_angle(*args) for args in zip(q, seed, jmin, jmax, strict=True)]
    return None if None in values else np.asarray(values)


def taught_target(name, q, seed, low, high, margin=0.02):
    """Resolve a taught pose relative to the preceding raw joint positions."""
    target, seed, low, high = (np.asarray(x, dtype=float) for x in (q, seed, low, high))
    if any(x.shape != (6,) for x in (target, seed, low, high)):
        raise ValueError("Expected six joint angles and limits")
    if not (np.isfinite(target).all() and np.isfinite(seed).all()):
        raise ValueError("Expected finite joint angles")
    lo, hi = low + margin, high - margin
    candidate = _nearest_equivalent(target, seed, lo, hi)
    if candidate is None:
        details = [f"{joint} target {angle:.4f} rad has no equivalent in [{a:.4f}, {b:.4f}] rad"
                   for joint, angle, ref, a, b in zip(JOINT_NAMES, target, seed, lo, hi)
                   if nearest_angle(angle, ref, a, b) is None]
        raise ValueError(f"{name} (including {margin} rad margin): " + ", ".join(details))
    delta = np.abs(candidate - seed)
    i = int(np.argmax(delta))
    if delta[i] > np.pi:
        raise ValueError(f"{name}: {JOINT_NAMES[i]} from {seed[i]:.4f} to {candidate[i]:.4f} rad "
                         f"requires {np.degrees(delta[i]):.1f} degrees, exceeding the 180 degree step limit")
    return candidate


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
        violations = set()
        for cand in sols:
            for j in range(6):
                if nearest_angle(cand[j], seed[j], lo[j], hi[j]) is None:
                    violations.add(JOINT_NAMES[j])
        detail = ", ".join(sorted(violations))
        raise IKError(
            f"no joint solution within limits for the tool at {np.round(p, 3).tolist()} "
            f"({len(sols)} kinematic solutions, limits violated across candidates: {detail})"
        )
    return q
