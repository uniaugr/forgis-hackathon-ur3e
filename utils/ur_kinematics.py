"""UR3 (CB3) kinematics for client-side Cartesian control: forward kinematics, a damped-least-squares step, and
quaternion / rotation-vector helpers. numpy only.

Frames: poses are in the robot's base frame, the same one as cell.state()["tcp_pose"] = [x, y, z, qx, qy, qz, qw]
(metres, unit quaternion with w last). The tool offset (flange -> TCP) is not hard-coded: `tool_offset` fits it from
one (joint angles, tcp_pose) sample read from the cell, so whatever tool.yaml says on the cell is what we use.
"""

from __future__ import annotations

import numpy as np

# UR3 (CB3), universal-robots.com "DH parameters for calculations of kinematics and dynamics".
D = np.array([0.1519, 0.0, 0.0, 0.11235, 0.08535, 0.0819])
A = np.array([0.0, -0.24365, -0.21325, 0.0, 0.0, 0.0])
ALPHA = np.array([np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0])


def _dh(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def flange(q) -> np.ndarray:
    """4x4 pose of the tool flange in the base frame for joint angles q (rad)."""
    T = np.eye(4)
    for i in range(6):
        T = T @ _dh(q[i], D[i], A[i], ALPHA[i])
    return T


def quat_to_R(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def pose_to_T(pose) -> np.ndarray:
    """[x, y, z, qx, qy, qz, qw] -> 4x4."""
    T = np.eye(4)
    T[:3, :3] = quat_to_R(*pose[3:7])
    T[:3, 3] = pose[:3]
    return T


def rotvec(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> rotation vector (axis * angle)."""
    cos = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if angle < 1e-7:
        return v / 2.0
    if np.pi - angle < 1e-4:  # near 180 degrees: the antisymmetric part vanishes, use the symmetric one
        axis = np.sqrt(np.clip((np.diag(R) + 1.0) / 2.0, 0.0, None))
        k = int(np.argmax(axis))
        axis = axis * np.where(np.sign(R[k, :]) * np.sign(R[:, k]) < 0, -1.0, 1.0)
        axis[k] = abs(axis[k])
        return axis / np.linalg.norm(axis) * angle
    return v / (2.0 * np.sin(angle)) * angle


def Rz(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def tool_offset(q, tcp_pose) -> np.ndarray:
    """The fixed transform flange -> TCP, fitted from one sample (joint angles, the cell's tcp_pose)."""
    return np.linalg.inv(flange(q)) @ pose_to_T(tcp_pose)


def tcp(q, offset: np.ndarray) -> np.ndarray:
    """4x4 pose of the TCP in the base frame."""
    return flange(q) @ offset


def jacobian(q, offset: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """6x6 geometric Jacobian of the TCP in the base frame (rows: vx vy vz wx wy wz), by finite differences."""
    q = np.asarray(q, dtype=float)
    T0 = tcp(q, offset)
    J = np.zeros((6, 6))
    for i in range(6):
        dq = q.copy()
        dq[i] += eps
        T1 = tcp(dq, offset)
        J[:3, i] = (T1[:3, 3] - T0[:3, 3]) / eps
        J[3:, i] = rotvec(T1[:3, :3] @ T0[:3, :3].T) / eps
    return J


def dls_step(q, offset: np.ndarray, twist_dt: np.ndarray, damping: float = 0.03) -> tuple[np.ndarray, float]:
    """Joint change dq that moves the TCP by twist_dt (3 translation m + 3 rotation rad, base frame), damped
    least squares. Returns (dq, smallest singular value of the Jacobian): a small one means near a singularity."""
    J = jacobian(q, offset)
    sigma_min = float(np.linalg.svd(J, compute_uv=False)[-1])
    dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), twist_dt)
    return dq, sigma_min
