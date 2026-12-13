"""The one place that defines the UR3 -> DROID frame. Training conversion and the closed-loop rollout both import it."""
import math

import numpy as np

from droid_adapter import DroidFrameMap

CRATE_XY = (0.36, -0.245)          # source_crate.center of the round-3 layouts (robot base frame, m)
TOOL_OFFSET_M = 0.1773             # flange -> fingertip TCP
YAW_HOME = math.atan2(-0.948, -0.314)
Z_REF = 0.0065                     # table-level reference: mean settled block height (m); a constant, not per episode
AHEAD = 0.5


def tool_down_R(yaw: float) -> np.ndarray:
    tx = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    tz = np.array([0.0, 0.0, -1.0])
    return np.column_stack([tx, np.cross(tz, tx), tz])


def frame_map() -> DroidFrameMap:
    return DroidFrameMap(np.array(CRATE_XY), tool_down_R(YAW_HOME), z_ref=Z_REF, ahead=AHEAD)


def tool_offset() -> np.ndarray:
    T = np.eye(4)
    T[2, 3] = TOOL_OFFSET_M
    return T
