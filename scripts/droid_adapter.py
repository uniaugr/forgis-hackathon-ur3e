"""Frame/pose conversions between our UR3 sim and GR00T's pretrained DROID embodiment (zero-shot probe).

The base model `nvidia/GR00T-N1.7-3B` knows a Franka arm (DROID): state = eef_9d (xyz + rot6d) + gripper (0 open..1
closed) + 7 joints, two cameras (exterior, wrist) with a 1 s history, 40-step action chunks in the same layout.
Our UR3 is not one of its pretrain embodiments, so this maps our tool pose into the DROID convention and back:

  * world: rotate about z by `psi` so the crate lies straight ahead (+x) at `ahead` m from the base, z measured from `z_ref`;
  * tool: rotate about the tool z by `delta` so the sim's start pose equals DROID's canonical "pointing down, x forward";
  * rotation: rot6d = first two ROWS of (R @ DROID_EEF_ROTATION_CORRECT), as in gr00t/data/state_action/droid_frame.py.

numpy only. `tests/test_droid_adapter.py` checks the round trip.
"""
from __future__ import annotations

import math

import numpy as np

DROID_EEF_ROTATION_CORRECT = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=np.float64)
FRANKA_DOWN = np.diag([1.0, -1.0, -1.0])  # Franka flange pointing straight down, x forward
FRANKA_READY_Q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])  # a typical DROID start; fed as joint state


def rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot6d_from_R(R: np.ndarray) -> np.ndarray:
    return (R @ DROID_EEF_ROTATION_CORRECT)[:2, :].reshape(6)


def R_from_rot6d(r6: np.ndarray) -> np.ndarray:
    r1, r2 = np.asarray(r6, dtype=np.float64).reshape(2, 3)
    r1 = r1 / np.linalg.norm(r1)
    r2 = r2 - r1 * (r1 @ r2)
    r2 = r2 / np.linalg.norm(r2)
    M = np.stack([r1, r2, np.cross(r1, r2)])
    return M @ DROID_EEF_ROTATION_CORRECT.T


class DroidFrameMap:
    def __init__(self, crate_xy, R_home_ur: np.ndarray, z_ref: float, ahead: float = 0.5, psi: float | None = None):
        c = np.asarray(crate_xy, dtype=np.float64)
        self.crate = np.array([c[0], c[1], 0.0])
        self.psi = float(-math.atan2(c[1], c[0]) if psi is None else psi)
        self.z_ref, self.ahead = float(z_ref), float(ahead)
        # tool yaw offset: Rz(psi) R_home Rz(delta) == FRANKA_DOWN
        Rd = R_home_ur.T @ rz(-self.psi) @ FRANKA_DOWN
        self.delta = float(math.atan2(Rd[1, 0], Rd[0, 0]))

    def to_droid(self, T_ur: np.ndarray) -> np.ndarray:
        """4x4 tool pose in our base frame -> eef_9d (xyz + rot6d) in the DROID convention."""
        p = rz(self.psi) @ (T_ur[:3, 3] - self.crate) + np.array([self.ahead, 0.0, 0.0])
        p[2] = T_ur[2, 3] - self.z_ref
        R = rz(self.psi) @ T_ur[:3, :3] @ rz(self.delta)
        return np.concatenate([p, rot6d_from_R(R)])

    def from_droid(self, eef9d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """eef_9d -> (position, rotation) in our base frame."""
        e = np.asarray(eef9d, dtype=np.float64)
        pd = e[:3].copy()
        z = pd[2] + self.z_ref
        pd[2] = 0.0
        p = rz(-self.psi) @ (pd - np.array([self.ahead, 0.0, 0.0])) + self.crate
        p[2] = z
        R = rz(-self.psi) @ R_from_rot6d(e[3:9]) @ rz(-self.delta)
        return p, R
